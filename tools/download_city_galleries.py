"""Download permissively licensed Wikimedia Commons photos for city slideshows.

Run from the project root with ``python tools/download_city_galleries.py``.
The catalog records each Commons file page, author, and license so attribution
travels with the offline image assets and the application bundle.
"""

from __future__ import annotations

import html
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from urllib.parse import urlencode
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "city_galleries"
CATALOG = OUT / "catalog.json"
API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "3d-globe-city-gallery/1.0 (offline educational photo gallery)"
MAX_WIDTH = 1800
ALLOWED_LICENSES = ("cc by", "cc-by", "creative commons attribution", "public domain", "cc0")

# The landmarks below are all within the municipality named in the city key.
# They are queried separately, and the exact landmark name is checked again
# against each candidate file before the image is accepted.
PLACES = {
    "New Delhi": ["Red Fort Delhi", "Qutb Minar Delhi", "Humayun's Tomb Delhi"],
    "Mumbai": ["Gateway of India Mumbai", "Chhatrapati Shivaji Terminus Mumbai", "Marine Drive Mumbai"],
    "Hyderabad": ["Charminar Hyderabad", "Golconda Fort Hyderabad", "Hussain Sagar Hyderabad"],
    "New York": ["Times Square New York City", "Central Park New York City", "Empire State Building New York City"],
    "London": ["Tower Bridge London", "Buckingham Palace London", "Tower of London"],
    "Tokyo": ["Sensō-ji Tokyo", "Shibuya Crossing Tokyo", "Tokyo Tower"],
    "Sydney": ["Sydney Opera House", "Sydney Harbour Bridge", "Queen Victoria Building Sydney"],
    "Paris": ["Eiffel Tower Paris", "Louvre Museum Paris", "Notre-Dame Cathedral Paris"],
    "Cairo": ["Cairo Tower", "Citadel of Cairo", "Khan el-Khalili Cairo"],
    "Nairobi": ["Nairobi National Museum", "Kenyatta International Convention Centre Nairobi", "Nairobi National Park"],
    "São Paulo": ["Museu de Arte de São Paulo Exterior", "Ibirapuera Park São Paulo", "São Paulo Cathedral"],
    "Singapore": ["Gardens by the Bay Singapore", "Merlion Park Singapore", "Marina Bay Sands Singapore"],
}
DISPLAY_NAMES = {
    "Museu de Arte de São Paulo Exterior": "MASP | São Paulo Museum of Art",
}


def slug(value: str) -> str:
    plain = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", plain.casefold()).strip("-")


def plain(value: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", value or ""))).strip()


def commons_search(query: str) -> list[dict]:
    params = {
        "action": "query", "generator": "search", "gsrnamespace": 6,
        "gsrsearch": query, "gsrlimit": 30,
        "prop": "imageinfo", "iiprop": "url|size|extmetadata",
        "iiurlwidth": MAX_WIDTH, "format": "json", "formatversion": 2,
    }
    request = Request(f"{API}?{urlencode(params)}", headers={"User-Agent": USER_AGENT})
    for attempt in range(7):
        try:
            with urlopen(request, timeout=45) as response:
                payload = json.load(response)
            return payload.get("query", {}).get("pages", [])
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 6:
                raise
            wait = int(exc.headers.get("Retry-After", 0) or 0)
            time.sleep(max(wait, min(60, 5 * (attempt + 1))))
    return []


def is_allowed(license_name: str) -> bool:
    normalized = license_name.casefold().replace("-sa", "")
    return any(token in normalized for token in ALLOWED_LICENSES)


def select_candidate(place: str, pages: list[dict]) -> dict | None:
    target_words = {word for word in re.findall(r"[a-z0-9]+", place.casefold())
                    if word not in {"of", "the", "and"}}
    candidates = []
    for page in pages:
        info = (page.get("imageinfo") or [{}])[0]
        title = page.get("title", "")
        title_words = set(re.findall(r"[a-z0-9]+", title.casefold()))
        meta = info.get("extmetadata", {})
        license_name = plain(meta.get("LicenseShortName", {}).get("value", ""))
        author = plain(meta.get("Artist", {}).get("value", ""))
        width, height = info.get("width", 0), info.get("height", 0)
        # Require the landmark's distinguishing words in the filename. This
        # prevents a general city or nearby-town photograph from being chosen.
        distinctive = target_words - {"mumbai", "delhi", "tokyo", "london", "paris",
                                      "cairo", "nairobi", "sydney", "singapore",
                                      "hyderabad", "new", "york", "city", "sao", "paulo"}
        required = distinctive or target_words
        if not required.issubset(title_words):
            continue
        if width < 1400 or height < 700 or width / max(1, height) > 2.5:
            continue
        if not is_allowed(license_name) or not author:
            continue
        image_url = info.get("thumburl") or info.get("url")
        if not image_url:
            continue
        candidates.append((width, height, page, info, license_name, author, image_url))
    if not candidates:
        return None
    _, _, page, info, license_name, author, image_url = max(candidates, key=lambda item: item[0])
    return {
        "title": place,
        "file": page["title"].removeprefix("File:"),
        "page_url": info.get("descriptionurl", ""),
        "author": author,
        "license": license_name,
        "license_url": plain(info.get("extmetadata", {}).get("LicenseUrl", {}).get("value", "")),
        "image_url": image_url,
    }


def download_image(url: str, path: Path) -> tuple[int, int]:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(7):
        try:
            with urlopen(request, timeout=90) as response:
                raw = np.frombuffer(response.read(), dtype=np.uint8)
            break
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 6:
                raise
            wait = int(exc.headers.get("Retry-After", 0) or 0)
            time.sleep(max(wait, min(60, 8 * (attempt + 1))))
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Wikimedia thumbnail could not be decoded: {url}")
    height, width = image.shape[:2]
    if width > MAX_WIDTH:
        image = cv2.resize(image, (MAX_WIDTH, round(height * MAX_WIDTH / width)),
                           interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise OSError(f"Could not save gallery image: {path}")
    return image.shape[1], image.shape[0]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = {"attribution": "Photos are Wikimedia Commons works; see per-image source and license.",
               "cities": {}}
    if CATALOG.is_file():
        try:
            catalog["cities"] = json.loads(CATALOG.read_text(encoding="utf-8")).get("cities", {})
        except (OSError, ValueError):
            pass
    failures = []
    total = sum(map(len, PLACES.values()))
    completed = 0
    for city, places in PLACES.items():
        entries = []
        for place in places:
            completed += 1
            saved = next((entry for entry in catalog["cities"].get(city, [])
                          if entry.get("query", entry.get("title")) == place
                          and (OUT / entry.get("image", "")).is_file()), None)
            if saved:
                entries.append(saved)
                print(f"[{completed}/{total}] HAVE {city}: {place}", flush=True)
                continue
            # Search by exact attraction and its requested city; the separate
            # title check in select_candidate rejects broad/nearby results.
            pages = commons_search(f'"{place}"')
            selected = select_candidate(place, pages)
            if selected is None:
                failures.append(f"{city} — {place}: no suitably licensed, high-resolution match")
                print(f"[{completed}/{total}] SKIP {city}: {place}", flush=True)
                time.sleep(4)
                continue
            filename = f"{slug(place)}.jpg"
            path = OUT / slug(city) / filename
            selected["title"] = DISPLAY_NAMES.get(place, place)
            selected["query"] = place
            try:
                width, height = download_image(selected.pop("image_url"), path)
            except Exception as exc:  # keep other cities usable if one file fails
                failures.append(f"{city} — {place}: {exc}")
                print(f"[{completed}/{total}] ERROR {city}: {place}: {exc}", flush=True)
                time.sleep(8)
                continue
            selected["image"] = f"{slug(city)}/{filename}"
            selected["width"] = width
            selected["height"] = height
            entries.append(selected)
            print(f"[{completed}/{total}] OK {city}: {place} ({width}x{height}, {selected['license']})", flush=True)
            time.sleep(4)
        if entries:
            catalog["cities"][city] = entries
            CATALOG.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    CATALOG.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Catalog: {CATALOG}")
    if failures:
        (OUT / "download_issues.txt").write_text("\n".join(failures) + "\n", encoding="utf-8")
        print(f"{len(failures)} photo(s) could not be downloaded; see {OUT / 'download_issues.txt'}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
