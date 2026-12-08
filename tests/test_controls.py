
import unittest
from unittest import mock
from types import SimpleNamespace
import numpy as np
import cv2
from datetime import datetime, timezone

from controls import (
    Controls,
    two_fingers_up,
    PITCH_LIMIT,
    MIN_DIAMETER,
    MAX_DIAMETER,
)
from earth import Earth, compose, _panel
from geography import CITIES, COUNTRY_BOUNDARIES
from weather import parse_weather_payload, weather_description
from solar import city_local_time, solar_subpoint, sun_direction
from missions import MissionController, MISSIONS


# --------------------------------------------------
# TEST HAND GENERATORS
# --------------------------------------------------

def hand(x, y=0.5, pinch=True):
    p = np.zeros((21, 3))
    p[:, :2] = [x, y]

    p[0, 1] = y + 0.12
    p[9, 1] = y - 0.04

    p[4, :2] = [x - 0.01, y]
    p[8, :2] = [
        x + 0.01 if pinch else x + 0.15,
        y,
    ]

    return p


def fingers(x=0.7):
    p = hand(x, pinch=False)

    p[4, :2] = [x - 0.1, 0.5]

    p[6, :2] = [x, 0.40]
    p[8, :2] = [x, 0.25]

    p[10, :2] = [x + 0.03, 0.40]
    p[12, :2] = [x + 0.03, 0.23]

    for tip, joint in [(16, 14), (20, 18)]:
        p[joint, :2] = [x, 0.43]
        p[tip, :2] = [x, 0.54]

    return p


def open_hand(x=0.3):
    p = hand(x)
    for offset, (joint, tip) in enumerate(((6, 8), (10, 12), (14, 16), (18, 20))):
        finger_x = x + offset * 0.025
        p[joint, :2] = [finger_x, 0.39]
        p[tip, :2] = [finger_x, 0.20]
    return p


def pair(distance):
    return {
        "Left": hand(0.5 - distance / 2),
        "Right": hand(0.5 + distance / 2),
    }


# --------------------------------------------------
# CONTROL TESTS
# --------------------------------------------------

class Tests(unittest.TestCase):

    def test_solar_subpoint_tracks_equinox_and_solstice(self):
        equinox = datetime(2024, 3, 20, 12, 7, tzinfo=timezone.utc)
        latitude, longitude = solar_subpoint(equinox)
        self.assertLess(abs(latitude), 1.0)
        self.assertLess(abs(longitude), 1.5)

        solstice = datetime(2024, 6, 20, 20, 51, tzinfo=timezone.utc)
        latitude, _ = solar_subpoint(solstice)
        self.assertAlmostEqual(latitude, 23.44, delta=0.25)

    def test_solar_direction_and_terminator_are_geographic(self):
        moment = datetime(2024, 3, 20, 12, 7, tzinfo=timezone.utc)
        sun = np.asarray(sun_direction(moment), dtype=np.float32)
        np.testing.assert_allclose(np.linalg.norm(sun), 1.0, atol=1e-6)
        terminator = Earth._terminator_vectors(sun)
        np.testing.assert_allclose(terminator @ sun, 0.0, atol=1e-6)

    def test_city_local_time_uses_timezone_and_daylight_saving(self):
        moment = datetime(2024, 7, 1, 12, 0, tzinfo=timezone.utc)
        new_york = next(city for city in CITIES if city.name == "New York")
        delhi = next(city for city in CITIES if city.name == "New Delhi")
        self.assertIn("08:00:00 EDT", city_local_time(new_york, moment))
        self.assertIn("17:30:00 IST", city_local_time(delhi, moment))

    def test_city_fly_to_centers_each_city_on_the_globe(self):
        renderer = Earth()
        for city in CITIES:
            yaw, pitch = renderer._view_angles_for_city(city)
            geographic = renderer._geo_vector(city.latitude, city.longitude)
            camera = renderer._geo_to_camera(
                geographic, renderer._view_rotation(yaw, pitch)
            )
            np.testing.assert_allclose(camera, (0, 0, 1), atol=1e-5)

    def test_camera_fly_to_interpolates_smoothly(self):
        control = Controls()
        control.visible = True
        control.yaw = 0.2
        control.pitch = 0.1
        control.center = np.array((0.3, 0.4))
        control.diameter = 0.3
        control.fly_to(1.2, -0.4, center=(0.5, 0.52), diameter=0.62,
                       duration=2.0, now=10.0)

        control.update({}, now=10.0)
        self.assertAlmostEqual(control.yaw, 0.2)
        control.update({}, now=11.0)
        self.assertAlmostEqual(control.yaw, 0.7)
        self.assertAlmostEqual(control.diameter, 0.46)
        control.update({}, now=12.0)
        self.assertAlmostEqual(control.yaw, 1.2)
        self.assertAlmostEqual(control.pitch, -0.4)
        np.testing.assert_allclose(control.center, (0.5, 0.52))
        self.assertAlmostEqual(control.diameter, 0.62)
        self.assertIsNone(control._camera_flight)

    def test_missions_fly_to_stops_and_highlight_their_routes(self):
        renderer = Earth()
        control = Controls()
        missions = MissionController()
        missions.start(1, renderer, control, now=10.0)
        self.assertEqual(renderer.selected_city.name, "Mumbai")
        self.assertTrue(control.visible)
        self.assertTrue(missions.active)

        control.update({}, now=11.35)
        self.assertTrue(missions.next_stop(renderer, control, now=11.4))
        self.assertEqual(renderer.selected_city.name, "London")
        self.assertEqual(
            (renderer.highlight_route.origin, renderer.highlight_route.destination),
            ("BOM", "LHR"),
        )
        self.assertTrue(missions.next_stop(renderer, control, now=12.8))
        self.assertEqual(renderer.selected_city.name, "New York")
        self.assertEqual(
            (renderer.highlight_route.origin, renderer.highlight_route.destination),
            ("LHR", "JFK"),
        )
        self.assertFalse(missions.next_stop(renderer, control, now=14.2))
        self.assertTrue(missions.completed)
        self.assertIsNone(renderer.highlight_route)
        self.assertIn("MISSION COMPLETE", missions.panel_lines[0])

    def test_mission_data_contains_offline_guided_tours(self):
        self.assertEqual(len(MISSIONS), 3)
        self.assertTrue(all(mission.stops for mission in MISSIONS))
        self.assertTrue(all(stop.narration for mission in MISSIONS for stop in mission.stops))

    def test_explore_button_is_visible_in_narrow_window(self):
        renderer = Earth()
        control = Controls()
        missions = MissionController()
        buttons = {}
        _panel(np.zeros((480, 640, 3), dtype=np.uint8), renderer,
               control, 30.0, buttons, missions)
        x0, _, x1, _ = buttons["explore"]
        self.assertGreaterEqual(x0, 0)
        self.assertLess(x1, 640)

    def summon(self):
        c = Controls()

        c.update(pair(0.06), 1, now=0)
        c.update(pair(0.4), 1, now=0.1)

        self.assertTrue(c.visible)

        return c

    # ----------------------------------------------
    # GLOBE CREATION
    # ----------------------------------------------

    def test_requires_join_then_separate(self):
        c = Controls()

        c.update(pair(0.4), 1)
        self.assertFalse(c.visible)

        c.update(pair(0.06), 1)
        self.assertFalse(c.visible)

        c.update(pair(0.4), 1)
        self.assertTrue(c.visible)

    def test_release_cancels_summon(self):
        c = Controls()

        c.update(pair(0.06), 1)
        c.update({}, 1)

        c.update(pair(0.4), 1)

        self.assertFalse(c.visible)

    # ----------------------------------------------
    # ZOOM AND POSITION
    # ----------------------------------------------

    def test_resize_both_directions(self):
        c = self.summon()

        size = c.diameter

        c.update(pair(0.7), 1)
        self.assertGreater(c.diameter, size)

        size = c.diameter

        c.update(pair(0.2), 1)
        self.assertLess(c.diameter, size)

    def test_zoom_limits(self):
        c = self.summon()

        c.update(pair(0.001), 1)

        self.assertGreaterEqual(
            c.diameter,
            MIN_DIAMETER,
        )

        c.update(pair(2.0), 1)

        self.assertLessEqual(
            c.diameter,
            MAX_DIAMETER,
        )

    def test_globe_position_changes(self):
        c = self.summon()

        old_center = c.center.copy()

        hands = {
        "Left": hand(0.25),
        "Right": hand(0.85),
        }

        c.update(hands, 1)

        self.assertFalse(
        np.array_equal(old_center, c.center)
        )

    # ----------------------------------------------
    # HAND GESTURE DETECTION
    # ----------------------------------------------

    def test_two_raised_fingers(self):
        p = fingers()

        self.assertTrue(two_fingers_up(p, 1))

        p[12] = [0.73, 0.54, 0]

        self.assertFalse(two_fingers_up(p, 1))

    def test_other_fingers_can_be_relaxed(self):
        p = fingers()

        p[12, 0] += 0.15

        self.assertTrue(two_fingers_up(p, 1))

        p = fingers()
        p[16, 1] = 0.2

        self.assertTrue(two_fingers_up(p, 1))

    def test_inverted_hand_not_detected(self):
        p = fingers()

        p[:, 1] = 1 - p[:, 1]

        self.assertFalse(two_fingers_up(p, 1))

    # ----------------------------------------------
    # ROTATION
    # ----------------------------------------------

    def swipe(
        self,
        c=None,
        fps=30,
        duration=0.4,
        pincher="Left",
        pointer="Right",
    ):
        c = self.summon() if c is None else c

        start = c.last_time + 0.1

        for i in range(round(fps * duration) + 1):

            x = 0.8 - 0.3 * i / (fps * duration)

            c.update(
                {
                    pincher: hand(0.3),
                    pointer: fingers(x),
                },
                1,
                now=start + i / fps,
            )

        return c

    def test_leftward_swipe_rotates_globe(self):
        c = self.swipe()

        self.assertLess(c.yaw, 0)
        self.assertLess(c.spin_speed, 0)

    def test_rightward_swipe_rotates_globe(self):
        c = self.summon()

        start = c.last_time + 0.1

        for i in range(13):

            x = 0.2 + 0.3 * i / 12

            c.update(
                {
                    "Left": hand(0.3),
                    "Right": fingers(x),
                },
                1,
                now=start + i / 30,
            )

        self.assertGreater(c.yaw, 0)
        self.assertGreater(c.spin_speed, 0)

    def test_either_hand_can_control_rotation(self):
        for pincher, pointer in [
            ("Left", "Right"),
            ("Right", "Left"),
        ]:
            c = self.swipe(
                pincher=pincher,
                pointer=pointer,
            )

            self.assertLess(c.yaw, 0)

    def test_vertical_swipe_changes_pitch(self):
        c = self.summon()

        initial_pitch = c.pitch
        start = c.last_time + 0.1

        for i in range(13):

            p = fingers(0.7)
            p[:, 1] -= 0.25 * i / 12

            c.update(
                {
                    "Left": hand(0.3),
                    "Right": p,
                },
                1,
                now=start + i / 30,
            )

        self.assertNotAlmostEqual(
            c.pitch,
            initial_pitch,
        )

    def test_pitch_stays_within_limits(self):
        c = self.summon()

        c.pitch = PITCH_LIMIT + 1

        c.update(
            {},
            1,
            now=c.last_time + 1,
        )

        self.assertLessEqual(
            c.pitch,
            PITCH_LIMIT,
        )

    # ----------------------------------------------
    # SPINNING AND FRICTION
    # ----------------------------------------------

    def test_held_pose_spins(self):
        for x in [0.15, 0.5, 0.85]:

            c = self.summon()
            p = fingers(x)

            for i in range(31):

                c.update(
                    {
                        "Left": hand(0.3),
                        "Right": p,
                    },
                    1,
                    now=0.2 + i / 30,
                )

            self.assertNotEqual(c.spin_speed, 0)

    def test_spin_coasts_after_release(self):
        c = self.swipe()

        yaw = c.yaw
        speed = abs(c.spin_speed)

        c.update(
            {},
            1,
            now=c.last_time + 0.1,
        )

        self.assertNotEqual(c.yaw, yaw)

        self.assertLess(
            abs(c.spin_speed),
            speed,
        )

    def test_spin_eventually_stops(self):
        c = self.swipe()

        c.update(
            {},
            1,
            now=c.last_time + 60,
        )

        self.assertEqual(c.spin_speed, 0)

    def test_rotation_speed_proportional_to_swipe(self):
        slow = self.swipe(duration=0.8)
        fast = self.swipe(duration=0.4)

        self.assertAlmostEqual(
            fast.spin_speed,
            2 * slow.spin_speed,
            delta=0.05,
        )

    def test_repeated_swipes_do_not_accumulate_speed(self):
        c = self.swipe()

        speed = c.spin_speed

        self.swipe(c=c)

        self.assertAlmostEqual(
            c.spin_speed,
            speed,
        )

    # ----------------------------------------------
    # PAUSE AND RESUME
    # ----------------------------------------------

    def test_pause_state_exists(self):
        c = self.summon()

        self.assertFalse(c.paused)

    def test_two_open_palms_pause_and_resume_after_hold(self):
        c = self.summon()
        c.yaw = 1.25
        hands = {"Left": open_hand(0.3), "Right": open_hand(0.7)}
        for now in (0.2, 0.6, 1.05):
            c.update(hands, 1, now=now)
        self.assertTrue(c.paused)
        self.assertEqual(c.yaw, 1.25)

        c.update({}, 1, now=1.2)
        for now in (2.2, 2.7, 3.1):
            c.update(hands, 1, now=now)
        self.assertFalse(c.paused)

    def test_held_fist_dismisses_visible_globe(self):
        c = self.summon()
        start = c.last_time + 0.1
        c.update({}, 1, now=start)
        c.update({"Left": hand(0.4)}, 1, now=start + 0.1)
        c.update({"Left": hand(0.4)}, 1, now=start + 0.95)
        self.assertFalse(c.visible)

    def test_two_hand_position_is_bounded(self):
        c = self.summon()
        c.update({"Left": hand(-1.0), "Right": hand(-0.4)}, 1,
                 now=c.last_time + 0.1)
        self.assertGreaterEqual(c.center[0], -0.25 * c.diameter / 2)

    def test_pause_preserves_rotation(self):
        c = self.summon()

        c.paused = True

        old_yaw = c.yaw

        c.update(
            {
                "Left": hand(0.3),
                "Right": fingers(0.7),
            },
            1,
            now=0.2,
        )

        self.assertEqual(c.yaw, old_yaw)

    def test_reset_clears_pause(self):
        c = self.summon()

        c.paused = True
        c.reset()

        self.assertFalse(c.paused)

    # ----------------------------------------------
    # RESET
    # ----------------------------------------------

    def test_reset_restores_initial_state(self):
        c = self.swipe()

        c.reset()

        self.assertFalse(c.visible)
        self.assertFalse(c.paused)

        self.assertEqual(c.yaw, 0)
        self.assertEqual(c.pitch, 0.12)

        self.assertEqual(c.spin_speed, 0)

        np.testing.assert_array_equal(
            c.center,
            [0.5, 0.5],
        )

    # ----------------------------------------------
    # RENDERING
    # ----------------------------------------------

    def test_renderer_initializes(self):
        renderer = Earth()

        self.assertIsNotNone(renderer.texture)
        self.assertEqual(renderer.texture.shape[:2], (4096, 8192))
        self.assertIn("earth_8k.jpg", renderer.texture_source)
        self.assertIsInstance(renderer.gpu, bool)

    def test_cloud_layer_uses_natural_texture(self):
        renderer = Earth()
        self.assertEqual(renderer.cloud_alpha.shape, renderer.texture.shape[:2])
        self.assertGreater(int(renderer.cloud_alpha.max()), 0)
        self.assertGreater(int(renderer.cloud_alpha.max()) - int(renderer.cloud_alpha.min()), 100)
        self.assertIn("earth_clouds_8192.png", renderer.cloud_source)

    def test_country_boundary_data_and_overlay(self):
        renderer = Earth()
        self.assertGreater(len(COUNTRY_BOUNDARIES), 100)
        self.assertGreater(int(np.count_nonzero(renderer.country_mask)), 1000)
        renderer.show_clouds = renderer.show_cities = renderer.show_routes = False
        renderer.show_atmosphere = False
        background = np.zeros((360, 640, 3), dtype=np.uint8)
        bordered = renderer.render(background, 0, 0.12, [0.5, 0.5], 0.45)
        renderer.show_country_borders = False
        plain = renderer.render(background, 0, 0.12, [0.5, 0.5], 0.45)
        self.assertFalse(np.array_equal(bordered, plain))

    def test_city_marker_can_be_selected(self):
        renderer = Earth()
        renderer.show_clouds = renderer.show_cities = renderer.show_routes = False
        renderer.show_country_borders = renderer.show_atmosphere = False
        background = np.zeros((360, 640, 3), dtype=np.uint8)
        renderer.render(background, -1.55, 0.12, [0.5, 0.5], 0.45)
        city = next(city for city in CITIES if city.name == "London")
        point = renderer._geo_to_camera(
            renderer._geo_vector(city.latitude, city.longitude),
            renderer._last_view[0],
        )
        x = renderer._last_view[1] + point[0] * renderer._last_view[3]
        y = renderer._last_view[2] - point[1] * renderer._last_view[3]
        self.assertTrue(renderer.select_city_at(round(x), round(y)))
        self.assertEqual(renderer.selected_city, city)

    def test_geographic_projection_matches_textured_surface(self):
        renderer = Earth()
        renderer.show_clouds = renderer.show_country_borders = False
        background = np.zeros((360, 640, 3), dtype=np.uint8)
        for yaw, pitch in ((-1.55, 0.12), (0.8, -0.35), (2.2, 0.6)):
            renderer.render(background, yaw, pitch, [0.5, 0.5], 0.45)
            rotation = renderer._last_view[0]
            for city in CITIES:
                geographic = renderer._geo_vector(city.latitude, city.longitude)
                camera = renderer._geo_to_camera(geographic, rotation)
                # The renderer maps each visible camera normal back to this
                # geographic coordinate to sample the equirectangular texture.
                np.testing.assert_allclose(camera @ rotation, geographic, atol=1e-6)
            route = next(iter(renderer._route_samples.values()))
            route_camera, _ = renderer._project(
                route, rotation, 0, 0, 1
            )
            np.testing.assert_allclose(route_camera @ rotation, route, atol=1e-6)

    def test_cloud_animation_does_not_move_country_borders(self):
        renderer = Earth()
        renderer.show_clouds = renderer.show_country_borders = True
        height, width = renderer.country_mask.shape
        map_x = np.tile(np.linspace(700, width - 700, 48, dtype=np.float32), (32, 1))
        map_y = np.tile(np.linspace(400, height - 400, 32, dtype=np.float32)[:, None], (1, 48))
        cloud_early, borders_early = renderer._remap_geographic_overlays(
            map_x, map_y, cloud_elapsed=0.0
        )
        cloud_later, borders_later = renderer._remap_geographic_overlays(
            map_x, map_y, cloud_elapsed=90.0
        )
        self.assertFalse(np.array_equal(cloud_early, cloud_later))
        np.testing.assert_array_equal(borders_early, borders_later)

    def test_weather_payload_parser_and_conditions(self):
        city = CITIES[0]
        records = parse_weather_payload([{"current": {
            "temperature_2m": 24.5, "relative_humidity_2m": 68,
            "precipitation": 0.0, "weather_code": 61,
            "wind_speed_10m": 12.0, "cloud_cover": 40,
        }}], [city])
        self.assertEqual(records[city.name]["temperature_c"], 24.5)
        self.assertEqual(weather_description(61), "Rain")

    def test_weather_overlay_renders_selected_city(self):
        renderer = Earth()
        renderer.show_clouds = renderer.show_routes = False
        renderer.show_country_borders = renderer.show_atmosphere = False
        renderer.show_weather = True
        renderer.weather_data = {renderer.selected_city.name: {
            "temperature_c": 24.5,
            "weather_code": 61,
            "humidity_percent": 68,
            "precipitation_mm": 0.0,
            "wind_kmh": 12.0,
            "cloud_percent": 40,
        }}
        background = np.zeros((360, 640, 3), dtype=np.uint8)
        frame = renderer.render(background, 0, 0.12, [0.5, 0.5], 0.45)
        self.assertEqual(frame.shape, background.shape)
        self.assertFalse(np.array_equal(frame, background))

    def test_gpu_renderer_cpu_fallback(self):
        renderer = Earth()

        self.assertIsInstance(
            renderer.gpu,
            bool,
        )
        self.assertIn("CPU", renderer.status)

    def test_hand_landmark_overlay_can_be_hidden_without_disabling_tracking(self):
        control = Controls()
        background = np.zeros((80, 120, 3), dtype=np.uint8)
        hands = {"Left": hand(0.4)}
        renderer = SimpleNamespace(show_hand_landmarks=False)

        with mock.patch("earth.draw_hands") as draw_overlay:
            compose(renderer, control, background, hands)
            draw_overlay.assert_not_called()

            renderer.show_hand_landmarks = True
            compose(renderer, control, background, hands)
            draw_overlay.assert_called_once()

    def test_only_sphere_changes_camera(self):
        renderer = Earth()
        c = Controls()

        bg = np.random.default_rng(1).integers(
            0,
            256,
            (360, 640, 3),
            dtype=np.uint8,
        )

        np.testing.assert_array_equal(
            compose(renderer, c, bg),
            bg,
        )

        c.visible = True

        image = compose(renderer, c, bg)

        self.assertFalse(
            np.array_equal(image, bg)
        )

    def test_renderer_handles_edge_positions(self):
        renderer = Earth()
        c = Controls()

        bg = np.zeros(
            (360, 640, 3),
            dtype=np.uint8,
        )

        c.visible = True

        for center in [
            [0, 0],
            [1, 1],
            [-2, -2],
        ]:
            c.center = np.array(center)

            image = compose(renderer, c, bg)

            self.assertEqual(
                image.shape,
                bg.shape,
            )

    def test_space_background(self):
        renderer = Earth()

        bg = renderer.space_background(
            1280,
            720,
            1.0,
        )

        self.assertEqual(
            bg.shape,
            (720, 1280, 3),
        )

        self.assertEqual(
            bg.dtype,
            np.uint8,
        )

    def test_city_markers_exist(self):
        renderer = Earth()

        self.assertGreater(
            len(renderer.city_markers),
            0,
        )

    def test_flight_routes_exist(self):
        renderer = Earth()

        self.assertGreater(
            len(renderer.routes),
            0,
        )
        self.assertTrue(all(route.origin in renderer.airports
                            and route.destination in renderer.airports
                            for route in renderer.routes))


# --------------------------------------------------
# RUN TESTS
# --------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
