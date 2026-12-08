"""Resource and writable-data paths shared by source and frozen builds."""

import os
from pathlib import Path
import sys


def resource_root():
    """Return the read-only bundle root or the source checkout root."""
    frozen_root = getattr(sys, "_MEIPASS", None)
    return Path(frozen_root) if frozen_root else Path(__file__).resolve().parent


def app_data_dir():
    """Return a per-user writable directory for preferences and model files."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "3d-globe"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "3d-globe"
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "3d-globe"


def model_path():
    """Writable MediaPipe model location (source checkout or user profile)."""
    root = app_data_dir() if getattr(sys, "frozen", False) else resource_root()
    return root / "models" / "hand_landmarker.task"


def bundled_model_path():
    return resource_root() / "models" / "hand_landmarker.task"
