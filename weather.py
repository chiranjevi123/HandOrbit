"""Non-blocking current-weather client for the optional city overlay."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from geography import CITIES


API_URL = "https://api.open-meteo.com/v1/forecast"
REFRESH_SECONDS = 15 * 60
CURRENT_FIELDS = "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m,cloud_cover"


def parse_weather_payload(payload, cities=CITIES):
    """Convert Open-Meteo's single or multi-location JSON into city records."""
    locations = payload if isinstance(payload, list) else [payload]
    if len(locations) != len(cities):
        raise ValueError(f"Expected weather for {len(cities)} cities, received {len(locations)}")
    result = {}
    for city, location in zip(cities, locations):
        current = location.get("current")
        if not isinstance(current, dict) or current.get("temperature_2m") is None:
            continue
        result[city.name] = {
            "temperature_c": float(current["temperature_2m"]),
            "humidity_percent": current.get("relative_humidity_2m"),
            "precipitation_mm": current.get("precipitation"),
            "weather_code": current.get("weather_code"),
            "wind_kmh": current.get("wind_speed_10m"),
            "cloud_percent": current.get("cloud_cover"),
            "time": current.get("time", ""),
        }
    return result


def _fetch(cities=CITIES, timeout=8):
    latitude = ",".join(f"{city.latitude:.4f}" for city in cities)
    longitude = ",".join(f"{city.longitude:.4f}" for city in cities)
    query = urlencode({
        "latitude": latitude,
        "longitude": longitude,
        "current": CURRENT_FIELDS,
        "timezone": "auto",
        "forecast_days": 1,
    })
    request = Request(f"{API_URL}?{query}", headers={"User-Agent": "3d-globe/1.0"})
    with urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return parse_weather_payload(payload, cities)


class WeatherClient:
    """Fetch weather on a worker thread and expose the last good snapshot."""

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="globe-weather")
        self._future = None
        self._last_request = -REFRESH_SECONDS
        self.data = {}
        self.status = "Weather is off (press W to load)"
        self.updated_at = None

    def refresh_if_due(self, now, force=False):
        if self._future is not None and not self._future.done():
            return
        if self._future is not None:
            try:
                self.data = self._future.result()
                self.updated_at = datetime.now(timezone.utc)
                self.status = "Live weather updated"
            except Exception as exc:  # Network/API failures leave the last snapshot intact.
                self.status = f"Weather unavailable: {exc}"
            self._future = None
        if force or now - self._last_request >= REFRESH_SECONDS:
            self._last_request = now
            self.status = "Loading current weather…"
            self._future = self._executor.submit(_fetch)

    def close(self):
        self._executor.shutdown(wait=False, cancel_futures=True)


def weather_description(code):
    """Short WMO weather text used in the city detail overlay."""
    if code is None:
        return "Conditions unavailable"
    code = int(code)
    if code == 0:
        return "Clear"
    if code in (1, 2):
        return "Mostly clear" if code == 1 else "Partly cloudy"
    if code == 3:
        return "Overcast"
    if code in (45, 48):
        return "Fog"
    if 51 <= code <= 67 or 80 <= code <= 82:
        return "Rain"
    if 71 <= code <= 77 or code in (85, 86):
        return "Snow"
    if code >= 95:
        return "Thunderstorm"
    return "Cloudy"
