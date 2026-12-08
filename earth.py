"""Webcam-driven hand controlled Earth application and OpenCV control panel."""

import argparse
import sys
import time
from collections import deque

import cv2
import numpy as np

from controls import Controls
from city_gallery import CityGallery
from missions import MissionController
from renderer import Earth
from settings import Settings
from solar import city_local_time
from tracking import (
    create_landmarker,
    draw_pinches,
    draw_skeletons,
    ensure_model,
    open_camera,
    read_camera,
    track_hands,
)
from weather import WeatherClient, weather_description


WINDOW = "Earth | Hand-Controlled Planetarium"


def draw_hands(frame, hands, pinching):
    """Draw landmark bones and pinch rings over the rendered scene."""
    draw_skeletons(frame, hands)
    draw_pinches(frame, hands, pinching)


def compose(renderer, control, background, hands=None):
    """Composite the globe and hand overlay on top of a camera or star field."""
    frame = (renderer.render(background, control.yaw, control.pitch,
                             control.center, control.diameter)
             if control.visible else background.copy())
    # Tracking stays active for gestures; this preference controls only the
    # visible landmark overlay, so summoning still works with a clean scene.
    if hands and getattr(renderer, "show_hand_landmarks", True):
        draw_hands(frame, hands, control.pinching)
    return frame


def _rounded_rectangle(frame, rect, color, radius=12, thickness=-1):
    """Draw a rounded OpenCV panel/button with antialiased corners."""
    x0, y0, x1, y1 = map(int, rect)
    radius = max(1, min(int(radius), (x1 - x0) // 2, (y1 - y0) // 2))
    if thickness < 0:
        cv2.rectangle(frame, (x0 + radius, y0), (x1 - radius, y1), color,
                      -1, cv2.LINE_AA)
        cv2.rectangle(frame, (x0, y0 + radius), (x1, y1 - radius), color,
                      -1, cv2.LINE_AA)
        for point in ((x0 + radius, y0 + radius), (x1 - radius, y0 + radius),
                      (x0 + radius, y1 - radius), (x1 - radius, y1 - radius)):
            cv2.circle(frame, point, radius, color, -1, cv2.LINE_AA)
        return
    cv2.line(frame, (x0 + radius, y0), (x1 - radius, y0), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x0 + radius, y1), (x1 - radius, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x0, y0 + radius), (x0, y1 - radius), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y0 + radius), (x1, y1 - radius), color, thickness, cv2.LINE_AA)
    for point, start in (((x0 + radius, y0 + radius), 180),
                         ((x1 - radius, y0 + radius), 270),
                         ((x1 - radius, y1 - radius), 0),
                         ((x0 + radius, y1 - radius), 90)):
        cv2.ellipse(frame, point, (radius, radius), 0, start, start + 90,
                    color, thickness, cv2.LINE_AA)


def _button_feedback(interaction, button_id, now):
    """Return whether a UI control is hovered or in its short pressed flash."""
    if interaction is None:
        return False, False
    hovered = interaction.get("hovered_button") == button_id
    pressed = interaction.get("pressed_button") == button_id
    pressed = pressed or (
        interaction.get("clicked_button") == button_id
        and now <= interaction.get("clicked_until", 0)
    )
    return hovered, pressed


def _draw_city_gallery(frame, renderer, gallery, button_rects, now=None,
                       interaction=None):
    """Draw the modern city slideshow card and its projected dotted leader."""
    button_rects.clear()
    if gallery is None or not gallery.is_open or gallery.current is None:
        return

    height, width = frame.shape[:2]
    view = getattr(renderer, "_last_view", None)
    if view is None:
        return
    rotation, cx, cy, radius = view
    side_space = {"right": width - (cx + radius) - 14,
                  "left": cx - radius - 14}
    side = max(side_space, key=side_space.get)
    card_width = min(330, int(side_space[side] - 8))
    if card_width < 150:
        return
    card_height = min(380, height - 194)
    if card_height < 190:
        return
    x0 = (round(cx + radius + 14) if side == "right"
          else round(cx - radius - 14 - card_width))
    x0 = max(8, min(width - card_width - 8, x0))
    y0 = max(124, min(height - card_height - 66, round(cy - card_height / 2)))
    x1, y1 = x0 + card_width, y0 + card_height

    city = renderer.selected_city
    city_point = renderer._geo_to_camera(
        renderer._geo_vector(city.latitude, city.longitude), rotation
    )
    if city_point[2] > 0:
        anchor = (int(round(cx + city_point[0] * radius)),
                  int(round(cy - city_point[1] * radius)))
        target = (x0 if side == "right" else x1, y0 + card_height // 2)
        dx, dy = target[0] - anchor[0], target[1] - anchor[1]
        distance = max(1.0, float(np.hypot(dx, dy)))
        for step in np.arange(0.0, distance, 10.0):
            point = (int(round(anchor[0] + dx * step / distance)),
                     int(round(anchor[1] + dy * step / distance)))
            cv2.circle(frame, point, 2, (70, 44, 30), -1, cv2.LINE_AA)
            cv2.circle(frame, point, 1, (255, 220, 120), -1, cv2.LINE_AA)
        cv2.circle(frame, anchor, 8, (255, 210, 100), 1, cv2.LINE_AA)
        cv2.circle(frame, anchor, 3, (120, 235, 255), -1, cv2.LINE_AA)

    shade = frame.copy()
    _rounded_rectangle(shade, (x0, y0, x1, y1), (34, 22, 17), 18)
    cv2.addWeighted(shade, 0.91, frame, 0.09, 0, frame)
    _rounded_rectangle(frame, (x0, y0, x1, y1), (255, 194, 74), 18, 1)
    cv2.line(frame, (x0 + 20, y0 + 3), (x0 + card_width // 2, y0 + 3),
             (255, 207, 85), 2, cv2.LINE_AA)
    cv2.line(frame, (x0 + card_width // 2, y0 + 3), (x1 - 20, y0 + 3),
             (205, 105, 205), 2, cv2.LINE_AA)

    image_x, image_y = x0 + 12, y0 + 44
    image_width = card_width - 24
    image_height = max(70, card_height - 168)
    photo = gallery.image()
    if photo is not None:
        source_h, source_w = photo.shape[:2]
        scale = max(image_width / source_w, image_height / source_h)
        resized = cv2.resize(photo, (max(image_width, round(source_w * scale)),
                                     max(image_height, round(source_h * scale))),
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        crop_x = (resized.shape[1] - image_width) // 2
        crop_y = (resized.shape[0] - image_height) // 2
        frame[image_y:image_y + image_height, image_x:image_x + image_width] = \
            resized[crop_y:crop_y + image_height, crop_x:crop_x + image_width]
        cv2.rectangle(frame, (image_x, image_y),
                      (image_x + image_width, image_y + image_height),
                      (255, 190, 79), 1, cv2.LINE_AA)

    city_label = (f"{city.name.upper()}  /  {city.country.upper()}"
                  if card_width >= 245 else city.name.upper())
    cv2.circle(frame, (x0 + 19, y0 + 25), 4, (255, 210, 97), -1, cv2.LINE_AA)
    cv2.putText(frame, city_label[:38], (x0 + 31, y0 + 29),
                cv2.FONT_HERSHEY_SIMPLEX,
                min(0.39, max(0.25, 0.39 * card_width / 330)),
                (255, 222, 146), 1, cv2.LINE_AA)
    title_y = y0 + card_height - 104
    title = gallery.current.title.upper()
    scale = min(0.48, max(0.25, 0.48 * card_width / 330))
    title_limit = max(14, round(36 * card_width / 330))
    cv2.putText(frame, title[:title_limit], (x0 + 12, title_y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (249, 250, 255), 1, cv2.LINE_AA)
    credit = f"{gallery.current.author}  |  {gallery.current.license}"
    credit_scale = min(0.28, max(0.18, 0.28 * card_width / 330))
    cv2.putText(frame, credit[:max(20, round(52 * card_width / 330))],
                (x0 + 12, title_y + 20), cv2.FONT_HERSHEY_SIMPLEX,
                credit_scale, (185, 194, 211), 1, cv2.LINE_AA)

    frame_now = time.perf_counter() if now is None else now
    status = f"{gallery.index + 1:02d}  /  {gallery.count:02d}     " \
             f"{'AUTO PLAY' if gallery.playing else 'PAUSED'}"
    cv2.putText(frame, status, (x0 + 12, y1 - 67), cv2.FONT_HERSHEY_SIMPLEX,
                0.31, (185, 215, 231), 1, cv2.LINE_AA)
    progress = (min(1.0, max(0.0, (frame_now - gallery._last_advance) / gallery.interval))
                if gallery.playing else 0.0)
    bar_x0, bar_x1, bar_y = x0 + 12, x1 - 12, image_y + image_height + 5
    cv2.line(frame, (bar_x0, bar_y), (bar_x1, bar_y), (72, 57, 65), 3, cv2.LINE_AA)
    cv2.line(frame, (bar_x0, bar_y),
             (bar_x0 + round((bar_x1 - bar_x0) * progress), bar_y),
             (255, 192, 71), 3, cv2.LINE_AA)

    controls_y0, controls_y1 = y1 - 57, y1 - 12
    labels = (("BACK", "PAUSE" if gallery.playing else "PLAY", "NEXT", "DONE")
              if card_width < 235 else
              ("PREV", "PAUSE" if gallery.playing else "PLAY", "NEXT", "CLOSE"))
    control_specs = (("previous", labels[0], 0.00, 0.24),
                     ("play", labels[1], 0.25, 0.56),
                     ("next", labels[2], 0.57, 0.78),
                     ("close", labels[3], 0.79, 1.00))
    for name, label, start, end in control_specs:
        bx0 = x0 + 10 + round((card_width - 20) * start)
        bx1 = x0 + 10 + round((card_width - 20) * end)
        button_rects[name] = (bx0, controls_y0, bx1, controls_y1)
        button_id = f"gallery:{name}"
        hovered, pressed = _button_feedback(interaction, button_id, frame_now)
        fill = ((224, 168, 82) if pressed else
                (217, 112, 55) if hovered else
                (139, 77, 55) if name == "play" else (62, 41, 38))
        edge = (255, 222, 126) if hovered or pressed else (151, 109, 80)
        inset = 2 if pressed else 0
        button_rect = (bx0 + inset, controls_y0 + inset,
                       bx1 - inset, controls_y1 - inset)
        _rounded_rectangle(frame, button_rect, fill, 11)
        _rounded_rectangle(frame, button_rect, edge, 11, 1)
        label_scale = min(0.48, max(0.29, 0.48 * card_width / 330))
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, label_scale, 1)[0]
        text_x = bx0 + max(4, (bx1 - bx0 - text_size[0]) // 2)
        baseline = controls_y0 + ((controls_y1 - controls_y0) + text_size[1]) // 2
        cv2.putText(frame, label, (text_x, baseline), cv2.FONT_HERSHEY_SIMPLEX,
                    label_scale,
                    (255, 250, 239) if hovered or pressed else (230, 232, 241),
                    1, cv2.LINE_AA)


def _panel(frame, renderer, control, fps, buttons, missions=None,
           gallery=None, gallery_buttons=None, now=None, interaction=None):
    height, width = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 116), (26, 18, 16), -1)
    cv2.rectangle(overlay, (0, height - 58), (width, height), (26, 18, 16), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    cv2.putText(frame, "EARTH  /  LIVE GESTURE SYSTEM", (22, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.62, (235, 245, 255), 1, cv2.LINE_AA)
    sun_lat = abs(renderer.solar_latitude)
    sun_lat_hemisphere = "N" if renderer.solar_latitude >= 0 else "S"
    sun_lon = abs(renderer.solar_longitude)
    sun_lon_hemisphere = "E" if renderer.solar_longitude >= 0 else "W"
    solar_label = (f"SUN {sun_lat:.0f}{sun_lat_hemisphere} "
                   f"{sun_lon:.0f}{sun_lon_hemisphere}")
    cv2.putText(frame, f"{renderer.status}   |   {fps:4.0f} FPS   |   "
                f"ROT {control.spin_speed:+.2f} rad/s   |   "
                f"{'PAUSED' if control.paused else 'LIVE'}   |   {solar_label}",
                (23, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (255, 218, 120), 1, cv2.LINE_AA)

    labels = (
        ("E  Explore", missions.active if missions else False, "explore"),
        ("P  Places", gallery.is_open if gallery else False, "places"),
        ("M  Cities", renderer.show_cities, "cities"),
        ("T  Routes", renderer.show_routes, "routes"),
        ("G  Glow", renderer.show_atmosphere, "glow"),
        ("C  Clouds", renderer.show_clouds, "clouds"),
        ("B  Space", renderer.show_space, "space"),
        ("O  Borders", renderer.show_country_borders, "borders"),
        ("W  Weather", renderer.show_weather, "weather"),
        ("H  Hide Hands", getattr(renderer, "show_hand_landmarks", True) is False,
         "hide_hands"),
        ("R  Reset", False, "reset"),
    )
    buttons.clear()
    x = 20
    for label, active, key in labels:
        text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)[0][0]
        button_width = text_width + 24
        button_id = f"top:{key}"
        feedback_time = now if now is not None else time.perf_counter()
        hovered, pressed = _button_feedback(interaction, button_id, feedback_time)
        color = ((219, 178, 77) if pressed else
                 (173, 103, 47) if hovered else
                 (123, 75, 39) if active else (51, 39, 38))
        rect = (x, 72, x + button_width, 108)
        _rounded_rectangle(frame, rect, color, 8)
        border = (255, 190, 73) if hovered or pressed else (98, 79, 76)
        _rounded_rectangle(frame, rect, border, 8, 1)
        cv2.putText(frame, label, (x + 12, 95), cv2.FONT_HERSHEY_SIMPLEX,
                    0.46, (235, 242, 250), 1, cv2.LINE_AA)
        buttons[key] = (x, 72, x + button_width, 108)
        x += button_width + 8

    city = renderer.selected_city
    weather = renderer.weather_data.get(city.name) if renderer.show_weather else None
    card = frame.copy()
    cv2.rectangle(card, (16, 124), (365, 248), (35, 22, 18), -1)
    cv2.addWeighted(card, 0.78, frame, 0.22, 0, frame)
    cv2.putText(frame, f"{city.name}  /  {city.country}", (28, 148),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{city.latitude:.2f}  {city.longitude:.2f}", (28, 170),
                cv2.FONT_HERSHEY_SIMPLEX, 0.39, (155, 193, 216), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Local time  {city_local_time(city)}", (28, 188),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 218, 120), 1, cv2.LINE_AA)
    if weather:
        detail = (f"{weather['temperature_c']:.1f} C  "
                  f"{weather_description(weather.get('weather_code'))}  "
                  f"RH {weather.get('humidity_percent', '--')}%")
        cv2.putText(frame, detail, (28, 205), cv2.FONT_HERSHEY_SIMPLEX,
                    0.34, (130, 220, 255), 1, cv2.LINE_AA)
        extra = (f"Rain {weather.get('precipitation_mm', '--')} mm  "
                 f"Clouds {weather.get('cloud_percent', '--')}%  "
                 f"Wind {weather.get('wind_kmh', '--')} km/h")
        cv2.putText(frame, extra, (28, 220), cv2.FONT_HERSHEY_SIMPLEX,
                    0.29, (145, 195, 218), 1, cv2.LINE_AA)
        cv2.putText(frame, "Weather data: Open-Meteo.com", (28, 237),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (130, 180, 208), 1, cv2.LINE_AA)
    elif renderer.show_weather:
        cv2.putText(frame, renderer.weather_status[:46], (28, 207),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (130, 180, 208), 1, cv2.LINE_AA)
        cv2.putText(frame, "Weather data: Open-Meteo.com", (28, 225),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (130, 180, 208), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "Click a city to fly there; Enter revisits it", (28, 209),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (130, 180, 208), 1, cv2.LINE_AA)

    if missions is not None:
        mission_x = max(380, width - 390)
        mission_y = 124
        mission_card = frame.copy()
        if gallery is None or not gallery.is_open:
            cv2.rectangle(mission_card, (mission_x, mission_y),
                          (width - 16, mission_y + 124), (35, 22, 18), -1)
            cv2.addWeighted(mission_card, 0.78, frame, 0.22, 0, frame)
            for line_index, line in enumerate(missions.panel_lines):
                y = mission_y + 23 + line_index * 23
                scale = 0.36 if line_index < 2 else 0.31
                color = (120, 218, 255) if line_index == 0 else (220, 232, 244)
                cv2.putText(frame, line[:58], (mission_x + 12, y),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    _draw_city_gallery(frame, renderer,
                       gallery if control.visible else None,
                       {} if gallery_buttons is None else gallery_buttons, now,
                       interaction)

    help_text = ("GESTURES  Two pinches summon  |  Pinch + two fingers swipe to rotate  |  "
                 "Two open palms pause / resume  |  Hold fist to dismiss")
    cv2.putText(frame, help_text, (20, height - 34), cv2.FONT_HERSHEY_SIMPLEX,
                0.43, (216, 226, 239), 1, cv2.LINE_AA)
    cv2.putText(frame, "E Explore / Next   P Places   1-3 Choose tour   N Next stop   X End   SPACE Pause   Q Quit",
                (20, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                (128, 185, 208), 1, cv2.LINE_AA)
    return frame


def _button_at(state, x, y):
    """Return the stable UI id under a pointer, prioritizing the gallery."""
    for name, (x0, y0, x1, y1) in state.get("gallery_buttons", {}).items():
        if x0 <= x <= x1 and y0 <= y <= y1:
            return f"gallery:{name}"
    for name, (x0, y0, x1, y1) in state.get("buttons", {}).items():
        if x0 <= x <= x1 and y0 <= y <= y1:
            return f"top:{name}"
    return None


def _mouse(event, x, y, flags, state):
    """Track hover/press feedback and activate OpenCV panel controls on click."""
    button_id = _button_at(state, x, y)
    if event == cv2.EVENT_MOUSEMOVE:
        state["hovered_button"] = button_id
        return
    if event == cv2.EVENT_LBUTTONDOWN:
        state["pressed_button"] = button_id
        return
    if event != cv2.EVENT_LBUTTONUP:
        return

    pressed_id = state.pop("pressed_button", None)
    if pressed_id is not None and pressed_id != button_id:
        return
    state["clicked_button"] = button_id
    state["clicked_until"] = time.perf_counter() + 0.16
    if button_id and button_id.startswith("gallery:"):
        gallery = state.get("gallery")
        if gallery is not None:
            name = button_id.split(":", 1)[1]
            if name == "previous":
                gallery.previous()
            elif name == "next":
                gallery.next()
            elif name == "play":
                gallery.toggle_playing()
            elif name == "close":
                gallery.close()
        return

    changed = False
    if button_id and button_id.startswith("top:"):
        name = button_id.split(":", 1)[1]
        renderer = state["renderer"]
        if name == "cities":
            renderer.show_cities = not renderer.show_cities
            changed = True
        elif name == "routes":
            renderer.show_routes = not renderer.show_routes
            changed = True
        elif name == "glow":
            renderer.show_atmosphere = not renderer.show_atmosphere
            changed = True
        elif name == "clouds":
            renderer.show_clouds = not renderer.show_clouds
            changed = True
        elif name == "borders":
            renderer.show_country_borders = not renderer.show_country_borders
            changed = True
        elif name == "weather":
            renderer.show_weather = not renderer.show_weather
            changed = True
            if renderer.show_weather:
                state["weather"].refresh_if_due(time.perf_counter())
        elif name == "explore":
            state["missions"].activate(renderer, state["control"])
            changed = True
        elif name == "places":
            state["gallery"].toggle(renderer.selected_city)
            changed = True
        elif name == "space":
            renderer.show_space = not renderer.show_space
            changed = True
        elif name == "hide_hands":
            renderer.show_hand_landmarks = not getattr(
                renderer, "show_hand_landmarks", True
            )
            changed = True
        elif name == "reset":
            state["control"].reset()
            state["missions"].stop_mission(renderer)
            state["gallery"].close()
    elif button_id is None:
        renderer = state["renderer"]
        if renderer.select_city_at(x, y):
            renderer.fly_to_city(renderer.selected_city, state["control"])
            state["gallery"].show(renderer.selected_city)
            changed = True
            if renderer.show_weather:
                state["weather"].refresh_if_due(time.perf_counter())
    if changed:
        _save_preferences(state)


def _save_preferences(state):
    return state["settings"].capture(
        state["renderer"], state["camera_index"], state["fullscreen"],
        state.get("window_size"),
    )


def _manual_key(key, control, dt):
    """Apply keyboard rotation and zoom from waitKeyEx scan codes."""
    if key in (2424832, 65361):
        control.yaw -= 1.4 * dt
    elif key in (2555904, 65363):
        control.yaw += 1.4 * dt
    elif key in (2490368, 65362):
        control.pitch = float(np.clip(control.pitch + 1.1 * dt, -1.35, 1.35))
    elif key in (2621440, 65364):
        control.pitch = float(np.clip(control.pitch - 1.1 * dt, -1.35, 1.35))
    elif key in (ord('+'), ord('='), 171):
        control.diameter = min(0.85, control.diameter + 0.45 * dt)
    elif key in (ord('-'), ord('_')):
        control.diameter = max(0.12, control.diameter - 0.45 * dt)


def main():
    parser = argparse.ArgumentParser(description="Hand-controlled 3D Earth")
    parser.add_argument("--camera", type=int, default=None, help="camera device index")
    parser.add_argument("--self-test", action="store_true",
                        help="initialize tracking and rendering without opening a webcam")
    args = parser.parse_args()

    camera = landmarker = None
    weather_client = None
    window_created = False
    settings = Settings()
    renderer = control = None
    fullscreen = settings.values["fullscreen"]
    camera_index = settings.values["camera_index"] if args.camera is None else args.camera
    window_size = (settings.values["window_width"], settings.values["window_height"])
    try:
        renderer = Earth()
        for name in ("show_cities", "show_routes", "show_country_borders",
                     "show_weather", "show_atmosphere", "show_clouds", "show_space",
                     "show_hand_landmarks"):
            setattr(renderer, name, settings.values[name])
        renderer.selected_city = next(
            (city for city in renderer.city_markers
             if city.name == settings.values["selected_city"]),
            renderer.city_markers[0],
        )
        control = Controls()
        gallery = CityGallery()
        missions = MissionController()
        landmarker = create_landmarker(ensure_model())
        if args.self_test:
            background = np.full((720, 1280, 3), 110, np.uint8)
            assert not track_hands(landmarker, background, 1)
            assert np.array_equal(compose(renderer, control, background), background)
            control.visible = True
            rendered = compose(renderer, control, background)
            assert rendered.shape == background.shape
            assert not np.array_equal(rendered, background)
            panel = _panel(rendered, renderer, control, 0.0, {}, missions, gallery, {})
            assert panel.shape == background.shape
            print(f"PASS: tracking and {renderer.status} rendering initialized without a webcam.")
            return 0

        camera = open_camera(camera_index)
        weather_client = WeatherClient()
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, *window_size)
        window_created = True
        ui = {"renderer": renderer, "control": control,
              "weather": weather_client, "settings": settings,
              "gallery": gallery, "gallery_buttons": {},
              "missions": missions,
              "camera_index": camera_index, "fullscreen": fullscreen,
              "window_size": window_size, "buttons": {}}
        cv2.setMouseCallback(WINDOW, _mouse, ui)
        if fullscreen:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        print("Join both pinches, then pull apart to summon Earth.")
        print("Two pinches move and zoom. Pinch + raised index/middle fingers rotates.")
        print("SPACE pauses; two open palms also pause/resume. Hold a fist to dismiss.")

        stamp = 0
        frame_times = deque(maxlen=30)
        previous = time.perf_counter()
        while True:
            preview = read_camera(camera, camera_index)
            height, width = preview.shape[:2]
            now = time.perf_counter()
            dt = min(max(now - previous, 0), 0.1)
            previous = now
            frame_times.append(now)
            fps = ((len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
                   if len(frame_times) > 1 and frame_times[-1] > frame_times[0] else 0.0)
            stamp = max(stamp + 1, int(now * 1000))
            hands = track_hands(landmarker, preview, stamp)
            control.update(hands, width / height, now=now)
            gallery.update(now)
            if renderer.show_weather:
                weather_client.refresh_if_due(now)
                renderer.weather_data = weather_client.data
                renderer.weather_status = weather_client.status
            background = (renderer.space_background(width, height)
                          if renderer.show_space else preview)
            frame = compose(renderer, control, background, hands)
            _panel(frame, renderer, control, fps, ui["buttons"], missions,
                   gallery, ui["gallery_buttons"], now, ui)
            cv2.imshow(WINDOW, frame)
            if not fullscreen:
                try:
                    _, _, actual_width, actual_height = cv2.getWindowImageRect(WINDOW)
                    if actual_width >= 800 and actual_height >= 500:
                        window_size = (actual_width, actual_height)
                        ui["window_size"] = window_size
                except cv2.error:
                    pass

            key = cv2.waitKeyEx(1)
            low = key & 0xFF
            if low in (27, ord("q"), ord("Q")):
                break
            if low == ord("r"):
                control.reset()
                gallery.close()
                missions.stop_mission(renderer)
            elif low == ord("f"):
                fullscreen = not fullscreen
                ui["fullscreen"] = fullscreen
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
                _save_preferences(ui)
            elif low == ord(" "):
                control.toggle_pause()
            elif low in (10, 13):
                renderer.fly_to_city(renderer.selected_city, control)
                gallery.show(renderer.selected_city, now)
            elif low == ord("p"):
                gallery.toggle(renderer.selected_city, now)
            elif low == ord("e"):
                missions.activate(renderer, control, now)
            elif low == ord("n"):
                missions.next_stop(renderer, control, now)
            elif low == ord("x"):
                missions.stop_mission(renderer)
            elif low in (ord("1"), ord("2"), ord("3")):
                missions.start(low - ord("1"), renderer, control, now)
            elif low == ord("m"):
                renderer.show_cities = not renderer.show_cities
                _save_preferences(ui)
            elif low == ord("h"):
                renderer.show_hand_landmarks = not renderer.show_hand_landmarks
                _save_preferences(ui)
            elif low == ord("t"):
                renderer.show_routes = not renderer.show_routes
                _save_preferences(ui)
            elif low == ord("g"):
                renderer.show_atmosphere = not renderer.show_atmosphere
                _save_preferences(ui)
            elif low == ord("c"):
                renderer.show_clouds = not renderer.show_clouds
                _save_preferences(ui)
            elif low == ord("o"):
                renderer.show_country_borders = not renderer.show_country_borders
                _save_preferences(ui)
            elif low == ord("w"):
                renderer.show_weather = not renderer.show_weather
                if renderer.show_weather:
                    weather_client.refresh_if_due(now)
                _save_preferences(ui)
            elif low == ord("b"):
                renderer.show_space = not renderer.show_space
                _save_preferences(ui)
            _manual_key(key, control, dt)
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
        return 0
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, OSError, ValueError, ImportError, cv2.error) as exc:
        print(f"Earth: {exc}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.release()
        if landmarker is not None:
            landmarker.close()
        if weather_client is not None:
            weather_client.close()
        if window_created:
            if renderer is not None:
                if not fullscreen:
                    try:
                        _, _, width, height = cv2.getWindowImageRect(WINDOW)
                        if width >= 800 and height >= 500:
                            window_size = (width, height)
                    except cv2.error:
                        pass
                _save_preferences({"settings": settings, "renderer": renderer,
                                   "camera_index": camera_index,
                                   "fullscreen": fullscreen,
                                   "window_size": window_size})
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
