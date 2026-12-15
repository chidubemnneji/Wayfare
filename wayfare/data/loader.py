"""Offline dataset loader.

The bundled ``south_asia.json`` holds curated cities and legs. On load, Wayfare
adds *derived* road legs between cities of the same country wherever there is no
curated road leg, using a simple, deterministic distance model:

* ``road_km = haversine_km * 1.4``
* speed: 50 km/h in India, 40 km/h in Sri Lanka, 30 km/h in Nepal or for any
  leg that touches a mountain city
* hours rounded to the nearest 0.5h (minimum 0.5h); legs over 12h are dropped
* cost: ``300 + int(6 * road_km)`` pence per person

Nothing here touches the network.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from importlib import resources
from pathlib import Path

from wayfare.models import City, Country, Dataset, Leg, Mode

ROAD_FACTOR = 1.4
SPEED_KMH: dict[Country, float] = {Country.IN: 50.0, Country.LK: 40.0, Country.NP: 30.0}
MOUNTAIN_SPEED_KMH = 30.0
MAX_ROAD_HOURS = 12.0
BASE_ROAD_COST = 300
ROAD_COST_PER_KM = 6
EARTH_RADIUS_KM = 6371.0

MOUNTAIN_CITIES: frozenset[str] = frozenset({"leh", "darjeeling", "rishikesh", "munnar", "ella"})
"""Hill and mountain cities where derived roads use the slow 30 km/h speed."""

DEFAULT_DATASET = "south_asia.json"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


def _round_half_hour(hours: float) -> float:
    return max(0.5, math.floor(hours * 2 + 0.5) / 2)


def derive_road_leg(x: City, y: City) -> Leg | None:
    """Return a derived road leg between two same-country cities, or None if too long."""
    if x.country != y.country:
        return None
    road_km = haversine_km(x.lat, x.lon, y.lat, y.lon) * ROAD_FACTOR
    if x.id in MOUNTAIN_CITIES or y.id in MOUNTAIN_CITIES:
        speed = MOUNTAIN_SPEED_KMH
    else:
        speed = SPEED_KMH[x.country]
    hours = _round_half_hour(road_km / speed)
    if hours > MAX_ROAD_HOURS:
        return None
    return Leg(
        a=x.id,
        b=y.id,
        mode=Mode.road,
        hours=hours,
        cost=BASE_ROAD_COST + int(ROAD_COST_PER_KM * road_km),
        overnight=False,
        source="derived",
    )


def derive_road_legs(cities: tuple[City, ...], curated: tuple[Leg, ...]) -> tuple[Leg, ...]:
    """Derived road legs for every same-country pair without a curated road leg, in a stable order."""
    have_road = {(leg.a, leg.b) for leg in curated if leg.mode == Mode.road}
    ordered = sorted(cities, key=lambda c: c.id)
    derived: list[Leg] = []
    for i, x in enumerate(ordered):
        for y in ordered[i + 1 :]:
            if (x.id, y.id) in have_road:
                continue
            leg = derive_road_leg(x, y)
            if leg is not None:
                derived.append(leg)
    return tuple(derived)


def load_raw(path: str | Path | None = None) -> dict[str, object]:
    if path is None:
        text = resources.files("wayfare.data").joinpath(DEFAULT_DATASET).read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError("dataset file must contain a JSON object")
    return raw


def load_dataset(path: str | Path | None = None, *, derive_roads: bool = True) -> Dataset:
    """Load a dataset from disk (the bundled South Asia dataset by default)."""
    if path is None and derive_roads:
        return _default_dataset()
    return _build(load_raw(path), derive_roads)


@lru_cache(maxsize=1)
def _default_dataset() -> Dataset:
    return _build(load_raw(None), True)


def _build(raw: dict[str, object], derive_roads: bool) -> Dataset:
    curated = Dataset.model_validate(raw)
    if not derive_roads:
        return curated
    derived = derive_road_legs(curated.cities, curated.legs)
    # Re-validate so the derived legs go through the same reference checks.
    return Dataset(
        version=curated.version,
        cities=curated.cities,
        legs=curated.legs + derived,
        fx_per_gbp=curated.fx_per_gbp,
    )
