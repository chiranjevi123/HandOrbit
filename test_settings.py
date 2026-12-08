"""Regression checks for persistent user preferences."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from settings import DEFAULTS, Settings


class SettingsTests(unittest.TestCase):
    def test_round_trip_and_unknown_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            settings = Settings(path)
            settings.update(show_routes=False, selected_city="Tokyo", not_a_setting=1)
            self.assertTrue(settings.save())

            loaded = Settings(path)
            self.assertFalse(loaded.values["show_routes"])
            self.assertEqual(loaded.values["selected_city"], "Tokyo")
            self.assertNotIn("not_a_setting", loaded.values)

    def test_bad_or_out_of_range_values_are_safe(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps({
                "camera_index": 100,
                "window_width": 10,
                "show_clouds": "yes",
                "selected_city": None,
            }), encoding="utf-8")
            settings = Settings(path)
            self.assertEqual(settings.values["camera_index"], 32)
            self.assertEqual(settings.values["window_width"], 800)
            self.assertEqual(settings.values["show_clouds"], DEFAULTS["show_clouds"])
            self.assertEqual(settings.values["selected_city"], DEFAULTS["selected_city"])

    def test_capture_persists_renderer_preferences(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(Path(directory) / "settings.json")
            renderer = SimpleNamespace(
                show_cities=False, show_routes=True, show_country_borders=False,
                show_weather=True, show_atmosphere=True, show_clouds=False,
                show_space=True, selected_city=SimpleNamespace(name="Tokyo"),
                show_hand_landmarks=False,
            )
            self.assertTrue(settings.capture(renderer, 2, True, (1600, 900)))
            loaded = Settings(settings.path)
            self.assertEqual(loaded.values["camera_index"], 2)
            self.assertTrue(loaded.values["fullscreen"])
            self.assertEqual((loaded.values["window_width"], loaded.values["window_height"]),
                             (1600, 900))
            self.assertFalse(loaded.values["show_cities"])
            self.assertFalse(loaded.values["show_country_borders"])
            self.assertFalse(loaded.values["show_hand_landmarks"])
            self.assertEqual(loaded.values["selected_city"], "Tokyo")


if __name__ == "__main__":
    unittest.main()
