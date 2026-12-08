"""Small, editable geographic datasets used by the Earth renderer."""

from dataclasses import dataclass
from pathlib import Path
import struct


@dataclass(frozen=True)
class City:
    name: str
    country: str
    latitude: float
    longitude: float
    timezone: str = "UTC"


@dataclass(frozen=True)
class Airport:
    code: str
    city: str
    latitude: float
    longitude: float


@dataclass(frozen=True)
class FlightRoute:
    origin: str
    destination: str
    label: str = ""


CITIES = [
    City("New Delhi", "India", 28.6139, 77.2090, "Asia/Kolkata"),
    City("Mumbai", "India", 19.0760, 72.8777, "Asia/Kolkata"),
    City("Hyderabad", "India", 17.3850, 78.4867, "Asia/Kolkata"),
    City("New York", "United States", 40.7128, -74.0060, "America/New_York"),
    City("London", "United Kingdom", 51.5072, -0.1276, "Europe/London"),
    City("Tokyo", "Japan", 35.6762, 139.6503, "Asia/Tokyo"),
    City("Sydney", "Australia", -33.8688, 151.2093, "Australia/Sydney"),
    City("Paris", "France", 48.8566, 2.3522, "Europe/Paris"),
    City("Cairo", "Egypt", 30.0444, 31.2357, "Africa/Cairo"),
    City("Nairobi", "Kenya", -1.2921, 36.8219, "Africa/Nairobi"),
    City("São Paulo", "Brazil", -23.5505, -46.6333, "America/Sao_Paulo"),
    City("Singapore", "Singapore", 1.3521, 103.8198, "Asia/Singapore"),
]

AIRPORTS = {
    "BOM": Airport("BOM", "Mumbai", 19.0896, 72.8656),
    "LHR": Airport("LHR", "London", 51.4700, -0.4543),
    "JFK": Airport("JFK", "New York", 40.6413, -73.7781),
    "HND": Airport("HND", "Tokyo", 35.5494, 139.7798),
    "CDG": Airport("CDG", "Paris", 49.0097, 2.5479),
    "SYD": Airport("SYD", "Sydney", -33.9399, 151.1753),
    "DEL": Airport("DEL", "New Delhi", 28.5562, 77.1000),
    "HYD": Airport("HYD", "Hyderabad", 17.2403, 78.4294),
}

ROUTES = [
    FlightRoute("BOM", "LHR", "Mumbai → London"),
    FlightRoute("JFK", "HND", "New York → Tokyo"),
    FlightRoute("HYD", "DEL", "Hyderabad → New Delhi"),
    FlightRoute("CDG", "SYD", "Paris → Sydney"),
    FlightRoute("LHR", "JFK", "London → New York"),
]


def load_country_boundaries(path=None):
    """Read the polygon rings from a Natural Earth polygon shapefile.

    The compact reader only handles the Polygon records used in this bundled
    country dataset, avoiding an additional GIS dependency at runtime.
    Returns rings as arrays of ``(latitude, longitude)`` pairs.
    """
    path = Path(path) if path else Path(__file__).resolve().parent / "assets" / "ne_110m_admin_0_countries.shp"
    data = path.read_bytes()
    if len(data) < 100 or struct.unpack_from(">i", data, 0)[0] != 9994:
        raise ValueError(f"Not a valid ESRI shapefile: {path}")

    rings = []
    offset = 100
    while offset + 8 <= len(data):
        _, content_words = struct.unpack_from(">2i", data, offset)
        offset += 8
        size = content_words * 2
        record = memoryview(data)[offset:offset + size]
        offset += size
        if len(record) < 44:
            continue
        shape_type = struct.unpack_from("<i", record, 0)[0]
        if shape_type not in (5, 15, 25):  # Polygon / PolygonZ / PolygonM
            continue
        part_count, point_count = struct.unpack_from("<2i", record, 36)
        parts_offset = 44
        points_offset = parts_offset + part_count * 4
        if part_count <= 0 or point_count <= 0 or points_offset + point_count * 16 > len(record):
            continue
        starts = struct.unpack_from(f"<{part_count}i", record, parts_offset)
        # Decode each part directly from the record. Shapefile coordinates
        # are X/Y (longitude/latitude), encoded as little-endian doubles.
        coords = [struct.unpack_from("<2d", record, points_offset + i * 16)
                  for i in range(point_count)]
        for index, begin in enumerate(starts):
            end = starts[index + 1] if index + 1 < len(starts) else point_count
            if end - begin >= 2:
                rings.append([(coords[i][1], coords[i][0]) for i in range(begin, end)])
    return rings


COUNTRY_BOUNDARIES = load_country_boundaries()
