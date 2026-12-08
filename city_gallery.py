"""Offline city photo slideshow and Wikimedia Commons attribution catalog."""

from dataclasses import dataclass
import json
from pathlib import Path
import time
import unicodedata

import cv2

from app_paths import resource_root


@dataclass(frozen=True)
class Photo:
    city: str
    title: str
    image_path: Path
    author: str
    license: str
    source_url: str
    license_url: str


class CityGallery:
    """Small state controller for bundled, automatically advancing city photos."""

    def __init__(self, catalog_path=None, interval=7.0):
        self.root = Path(catalog_path).parent if catalog_path else resource_root() / "assets" / "city_galleries"
        path = Path(catalog_path) if catalog_path else self.root / "catalog.json"
        self.catalog_path = path
        self.interval = max(2.0, float(interval))
        self.photos = {}
        self._image_cache = {}
        self.city = None
        self.index = 0
        self.is_open = False
        self.playing = True
        self._last_advance = time.monotonic()
        self._load()

    def _load(self):
        """Load only image entries that exist within the bundled gallery root."""
        try:
            raw = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        root = self.root.resolve()
        for city, entries in raw.get("cities", {}).items():
            photos = []
            for entry in entries:
                image_path = (self.root / entry.get("image", "")).resolve()
                if root not in image_path.parents or not image_path.is_file():
                    continue
                photos.append(Photo(
                    city=city,
                    title=str(entry.get("title", city)),
                    image_path=image_path,
                    author=str(entry.get("author", "Unknown")),
                    license=str(entry.get("license", "See source")),
                    source_url=str(entry.get("page_url", "")),
                    license_url=str(entry.get("license_url", "")),
                ))
            if photos:
                self.photos[city] = photos

    @property
    def available(self):
        return bool(self.photos)

    @property
    def current(self):
        entries = self.photos.get(self.city or (), ())
        if not entries:
            return None
        return entries[self.index % len(entries)]

    @property
    def count(self):
        return len(self.photos.get(self.city or (), ()))

    def show(self, city, now=None):
        """Open a city gallery and restart its slideshow when the city changes."""
        name = city.name if hasattr(city, "name") else str(city)
        if name not in self.photos:
            self.city = name
            self.is_open = False
            return False
        changed = name != self.city
        self.city = name
        if changed:
            self.index = 0
        self.is_open = True
        self.playing = True
        self._last_advance = time.monotonic() if now is None else float(now)
        return True

    def close(self):
        self.is_open = False

    def toggle(self, city=None, now=None):
        if self.is_open:
            self.close()
            return False
        return self.show(city or self.city or "", now)

    def next(self, now=None):
        if not self.count:
            return
        self.index = (self.index + 1) % self.count
        self._last_advance = time.monotonic() if now is None else float(now)

    def previous(self, now=None):
        if not self.count:
            return
        self.index = (self.index - 1) % self.count
        self._last_advance = time.monotonic() if now is None else float(now)

    def toggle_playing(self, now=None):
        self.playing = not self.playing
        self._last_advance = time.monotonic() if now is None else float(now)

    def update(self, now=None):
        """Advance at most one photo when the slideshow timer expires."""
        moment = time.monotonic() if now is None else float(now)
        if self.is_open and self.playing and self.count > 1 and moment - self._last_advance >= self.interval:
            self.next(moment)

    def image(self, photo=None):
        """Read and cache a gallery photo; return None for a missing/invalid file."""
        photo = photo or self.current
        if photo is None:
            return None
        key = photo.image_path
        if key not in self._image_cache:
            self._image_cache[key] = cv2.imread(str(key), cv2.IMREAD_COLOR)
        return self._image_cache[key]


def normalize_city_name(name):
    """Accent-insensitive city key for future catalog aliases and lookups."""
    return unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().casefold()
