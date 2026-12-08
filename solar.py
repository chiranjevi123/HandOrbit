"""Dependency-light solar position and city-local-time helpers."""

from datetime import datetime, timezone
import math
from zoneinfo import ZoneInfo


UTC = timezone.utc


def solar_subpoint(moment=None):
    """Approximate the Sun's latitude/longitude directly above Earth.

    Uses NOAA's fractional-year equation-of-time and declination equations.
    For the live globe, their sub-degree accuracy is more than sufficient.
    ``moment`` must be timezone-aware; omitted means current UTC.
    """
    moment = datetime.now(UTC) if moment is None else moment
    if moment.tzinfo is None:
        raise ValueError("solar position requires a timezone-aware datetime")
    utc = moment.astimezone(UTC)
    days_in_year = 366 if _is_leap_year(utc.year) else 365
    hour = (utc.hour + utc.minute / 60 + utc.second / 3600
            + utc.microsecond / 3_600_000_000)
    gamma = (2 * math.pi / days_in_year) * (utc.timetuple().tm_yday - 1
                                               + (hour - 12) / 24)
    equation_of_time = 229.18 * (
        0.000075 + 0.001868 * math.cos(gamma) - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma) - 0.040849 * math.sin(2 * gamma)
    )
    declination = (
        0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma) + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma) + 0.00148 * math.sin(3 * gamma)
    )
    utc_minutes = hour * 60
    longitude = (720 - utc_minutes - equation_of_time) / 4
    longitude = (longitude + 180) % 360 - 180
    return math.degrees(declination), longitude


def _is_leap_year(year):
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def sun_direction(moment=None):
    """Return the unit Sun direction in the renderer's Earth coordinate frame."""
    latitude, longitude = solar_subpoint(moment)
    lat, lon = math.radians(latitude), math.radians(longitude)
    return (
        math.cos(lat) * math.sin(lon),
        math.sin(lat),
        math.cos(lat) * math.cos(lon),
    )


def city_local_time(city, moment=None):
    """Format an aware city's current local date, time, and DST abbreviation."""
    moment = datetime.now(UTC) if moment is None else moment
    if moment.tzinfo is None:
        raise ValueError("city local time requires a timezone-aware datetime")
    return moment.astimezone(ZoneInfo(city.timezone)).strftime(
        "%a %d %b  %H:%M:%S %Z"
    )
