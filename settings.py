"""Small, atomic JSON preferences store for the desktop application."""

import json
import os
from pathlib import Path
import tempfile

from app_paths import app_data_dir


DEFAULTS = {
    "camera_index": 0,
    "window_width": 1280,
    "window_height": 720,
    "fullscreen": False,
    "show_cities": True,
    "show_routes": True,
    "show_country_borders": True,
    "show_weather": False,
    "show_atmosphere": True,
    "show_clouds": True,
    "show_space": False,
    "show_hand_landmarks": True,
    "selected_city": "New Delhi",
}


class Settings:
    """Load and persist only known, validated preferences."""

    def __init__(self, path=None):
        self.path = Path(path) if path else app_data_dir() / "settings.json"
        self.values = dict(DEFAULTS)
        self.error = ""
        self.load()

    def load(self):
        try:
            values = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(values, dict):
                raise ValueError("settings root must be an object")
            for key, default in DEFAULTS.items():
                value = values.get(key, default)
                if isinstance(default, bool):
                    value = value if isinstance(value, bool) else default
                elif isinstance(default, int):
                    value = value if isinstance(value, int) else default
                elif isinstance(default, str):
                    value = value if isinstance(value, str) else default
                self.values[key] = value
            self.values["camera_index"] = max(0, min(self.values["camera_index"], 32))
            self.values["window_width"] = max(800, min(self.values["window_width"], 7680))
            self.values["window_height"] = max(500, min(self.values["window_height"], 4320))
            self.error = ""
        except FileNotFoundError:
            pass
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self.error = f"Could not read preferences: {exc}"
        return self.values

    def update(self, **values):
        for key, value in values.items():
            if key in DEFAULTS:
                self.values[key] = value

    def save(self):
        """Atomically write settings; return false if the profile is read-only."""
        temporary = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent,
                prefix="settings-", suffix=".tmp", delete=False
            ) as output:
                temporary = Path(output.name)
                json.dump(self.values, output, indent=2)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            temporary.replace(self.path)
            self.error = ""
            return True
        except OSError as exc:
            self.error = f"Could not save preferences: {exc}"
            return False
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def capture(self, renderer, camera_index, fullscreen, window_size=None):
        width, height = window_size or (
            self.values["window_width"], self.values["window_height"]
        )
        self.update(
            camera_index=int(camera_index),
            fullscreen=bool(fullscreen),
            window_width=int(width),
            window_height=int(height),
            show_cities=renderer.show_cities,
            show_routes=renderer.show_routes,
            show_country_borders=renderer.show_country_borders,
            show_weather=renderer.show_weather,
            show_atmosphere=renderer.show_atmosphere,
            show_clouds=renderer.show_clouds,
            show_space=renderer.show_space,
            show_hand_landmarks=getattr(renderer, "show_hand_landmarks", True),
            selected_city=renderer.selected_city.name,
        )
        return self.save()
