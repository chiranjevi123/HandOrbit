"""Tests for the offline city photo slideshow controller."""

import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from city_gallery import CityGallery
from earth import _draw_city_gallery, _mouse
from renderer import Earth


class CityGalleryTests(unittest.TestCase):
    def make_gallery(self, root, interval=7):
        root = Path(root)
        entries = []
        for index, title in enumerate(("Red Fort Delhi", "Qutb Minar Delhi")):
            image_path = root / "new-delhi" / f"slide-{index}.jpg"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            self.assertTrue(cv2.imwrite(str(image_path), np.full((20, 32, 3), index * 80, np.uint8)))
            entries.append({
                "title": title,
                "image": f"new-delhi/{image_path.name}",
                "author": "Test photographer",
                "license": "CC BY-SA 4.0",
                "page_url": "https://commons.wikimedia.org/wiki/File:Example.jpg",
                "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            })
        (root / "catalog.json").write_text(json.dumps({"cities": {"New Delhi": entries}}),
                                            encoding="utf-8")
        return CityGallery(root / "catalog.json", interval=interval)

    def test_city_selection_opens_matching_gallery(self):
        with tempfile.TemporaryDirectory() as directory:
            gallery = self.make_gallery(directory)
            self.assertTrue(gallery.show(SimpleNamespace(name="New Delhi"), now=10))
            self.assertTrue(gallery.is_open)
            self.assertEqual(gallery.current.title, "Red Fort Delhi")
            self.assertEqual(gallery.count, 2)

    def test_slideshow_advances_and_can_pause(self):
        with tempfile.TemporaryDirectory() as directory:
            gallery = self.make_gallery(directory, interval=3)
            gallery.show("New Delhi", now=10)
            gallery.update(12.9)
            self.assertEqual(gallery.index, 0)
            gallery.update(13)
            self.assertEqual(gallery.index, 1)
            gallery.toggle_playing(now=13)
            gallery.update(20)
            self.assertEqual(gallery.index, 1)

    def test_previous_and_next_wrap(self):
        with tempfile.TemporaryDirectory() as directory:
            gallery = self.make_gallery(directory)
            gallery.show("New Delhi", now=1)
            gallery.previous(now=2)
            self.assertEqual(gallery.index, 1)
            gallery.next(now=3)
            self.assertEqual(gallery.index, 0)

    def test_catalog_rejects_paths_outside_gallery_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "gallery"
            root.mkdir()
            outside = Path(directory) / "outside.jpg"
            self.assertTrue(cv2.imwrite(str(outside), np.zeros((12, 12, 3), np.uint8)))
            (root / "catalog.json").write_text(json.dumps({"cities": {"New Delhi": [{
                "title": "Outside image", "image": "../outside.jpg",
            }]}}), encoding="utf-8")
            gallery = CityGallery(root / "catalog.json")
            self.assertFalse(gallery.show("New Delhi"))
            self.assertFalse(gallery.available)

    def test_bundled_gallery_has_three_photos_per_mapped_city(self):
        gallery = CityGallery()
        self.assertEqual(len(gallery.photos), 12)
        self.assertTrue(all(len(photos) == 3 for photos in gallery.photos.values()))
        for photos in gallery.photos.values():
            self.assertTrue(all(photo.author and photo.license and photo.source_url for photo in photos))

    def test_gallery_card_and_controls_stay_outside_the_globe(self):
        with tempfile.TemporaryDirectory() as directory:
            gallery = self.make_gallery(directory)
            gallery.show("New Delhi", now=1)
            renderer = SimpleNamespace(
                _last_view=(np.eye(3, dtype=np.float32), 640, 360, 220),
                selected_city=SimpleNamespace(name="New Delhi", country="India",
                                              latitude=0.0, longitude=0.0),
                _geo_vector=Earth._geo_vector,
                _geo_to_camera=Earth._geo_to_camera,
            )
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            controls = {}
            with patch("earth.cv2.circle", wraps=cv2.circle) as circle:
                _draw_city_gallery(frame, renderer, gallery, controls)
            self.assertEqual(set(controls), {"previous", "play", "next", "close"})
            self.assertTrue(all(rect[0] >= 640 + 220 for rect in controls.values()))
            self.assertTrue(all(rect[3] - rect[1] >= 40 for rect in controls.values()))
            self.assertGreater(circle.call_count, 0)  # city marker and dotted leader

    def test_gallery_buttons_track_hover_press_and_click(self):
        clicks = []
        state = {
            "gallery_buttons": {"next": (20, 30, 100, 76)},
            "buttons": {},
            "gallery": SimpleNamespace(next=lambda: clicks.append("next")),
        }
        _mouse(cv2.EVENT_MOUSEMOVE, 50, 50, 0, state)
        self.assertEqual(state["hovered_button"], "gallery:next")
        _mouse(cv2.EVENT_LBUTTONDOWN, 50, 50, 0, state)
        self.assertEqual(state["pressed_button"], "gallery:next")
        _mouse(cv2.EVENT_LBUTTONUP, 50, 50, 0, state)
        self.assertEqual(clicks, ["next"])
        self.assertEqual(state["clicked_button"], "gallery:next")


if __name__ == "__main__":
    unittest.main()
