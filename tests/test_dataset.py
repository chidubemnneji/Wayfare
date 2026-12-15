from __future__ import annotations

import json
from collections import Counter
from itertools import combinations

import pytest

from wayfare.data.loader import (
    MAX_ROAD_HOURS,
    MOUNTAIN_CITIES,
    derive_road_leg,
    haversine_km,
    load_dataset,
    load_raw,
)
from wayfare.models import Country, Dataset, Mode


def test_city_counts(dataset: Dataset) -> None:
    by_country = Counter(c.country for c in dataset.cities)
    assert len(dataset.cities) == 30
    assert by_country == {Country.IN: 18, Country.NP: 5, Country.LK: 7}


def test_expected_hubs(dataset: Dataset) -> None:
    hubs = {c.id for c in dataset.cities if c.hub}
    assert {"delhi", "mumbai", "kochi", "kolkata", "kathmandu", "colombo"} <= hubs


@pytest.mark.parametrize(
    ("city", "closed"),
    [
        ("leh", {11, 12, 1, 2, 3, 4}),
        ("trincomalee", {11, 12, 1}),
        ("chitwan", {7, 8}),
    ],
)
def test_seasonal_closures(dataset: Dataset, city: str, closed: set[int]) -> None:
    assert dataset.city(city).closed_months == closed


def test_curated_leg_count_and_modes(dataset: Dataset) -> None:
    curated = [leg for leg in dataset.legs if leg.source == "curated"]
    assert 40 <= len(curated) <= 60
    assert {leg.mode for leg in curated} == set(Mode)


def test_all_three_countries_are_linked(dataset: Dataset) -> None:
    pairs = {
        frozenset({dataset.city(leg.a).country, dataset.city(leg.b).country})
        for leg in dataset.legs
        if dataset.city(leg.a).country != dataset.city(leg.b).country
    }
    assert frozenset({Country.IN, Country.NP}) in pairs
    assert frozenset({Country.IN, Country.LK}) in pairs


def test_network_is_connected(dataset: Dataset) -> None:
    start = dataset.cities[0].id
    seen = {start}
    frontier = [start]
    while frontier:
        for n in dataset.neighbours(frontier.pop()):
            if n not in seen:
                seen.add(n)
                frontier.append(n)
    assert seen == {c.id for c in dataset.cities}


def test_derived_legs_follow_the_rules(dataset: Dataset) -> None:
    curated_roads = {(leg.a, leg.b) for leg in dataset.legs if leg.source == "curated" and leg.mode == Mode.road}
    derived = [leg for leg in dataset.legs if leg.source == "derived"]
    assert derived
    for leg in derived:
        a, b = dataset.city(leg.a), dataset.city(leg.b)
        assert a.country == b.country
        assert leg.mode == Mode.road and not leg.overnight
        assert (leg.a, leg.b) not in curated_roads
        assert 0.5 <= leg.hours <= MAX_ROAD_HOURS
        assert (leg.hours * 2) == int(leg.hours * 2)
        road_km = haversine_km(a.lat, a.lon, b.lat, b.lon) * 1.4
        assert leg.cost == 300 + int(6 * road_km)
        if a.country == Country.NP or a.id in MOUNTAIN_CITIES or b.id in MOUNTAIN_CITIES:
            speed = 30
        else:
            speed = {Country.IN: 50, Country.LK: 40}[a.country]
        assert abs(leg.hours - road_km / speed) <= 0.25 + 1e-9


def test_every_short_same_country_pair_has_a_road(dataset: Dataset) -> None:
    for x, y in combinations(dataset.cities, 2):
        if x.country != y.country:
            continue
        expected = derive_road_leg(x, y)
        roads = [leg for leg in dataset.legs_between(x.id, y.id) if leg.mode == Mode.road]
        if expected is not None:
            assert len(roads) == 1


def test_known_derived_leg(dataset: Dataset) -> None:
    # Kandy to Sigiriya: about 77 km as the crow flies, ~108 km by road at 40 km/h.
    leg = next(leg for leg in dataset.legs_between("kandy", "sigiriya") if leg.mode == Mode.road)
    assert leg.source == "derived"
    assert leg.hours == 2.5


def test_haversine_delhi_agra() -> None:
    assert haversine_km(28.6139, 77.2090, 27.1767, 78.0081) == pytest.approx(178, abs=3)


def test_loading_is_deterministic() -> None:
    first = load_dataset(derive_roads=True, path=None)
    from wayfare.data import loader

    second = loader._build(load_raw(None), True)
    assert first == second
    assert first.model_dump_json() == second.model_dump_json()


def test_load_without_derived_roads() -> None:
    ds = load_dataset(derive_roads=False)
    assert all(leg.source == "curated" for leg in ds.legs)


def test_load_from_explicit_path(tmp_path) -> None:  # type: ignore[no-untyped-def]
    raw = load_raw(None)
    path = tmp_path / "copy.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert load_dataset(path) == load_dataset()


def test_money_and_scores_are_integers(dataset: Dataset) -> None:
    for city in dataset.cities:
        assert type(city.nightly_cost) is int
        assert all(type(v) is int for v in city.tags.values())
    for leg in dataset.legs:
        assert type(leg.cost) is int
