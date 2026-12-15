from __future__ import annotations

from datetime import date

import pytest

from tests.conftest import make_brief, make_city, make_member
from wayfare.models import ChosenLeg, Dataset, Itinerary, Stop
from wayfare.scoring import (
    NIGHT_DECAY,
    check_itinerary,
    city_appeal,
    group_utility,
    stop_utility,
    trip_cost,
)


def test_night_decay_table() -> None:
    assert NIGHT_DECAY == (10, 7, 5, 3, 2, 1, 1)


def test_city_appeal_is_weighted_sum() -> None:
    member = make_member(weights={"culture": 3, "food": 2, "beach": 0})
    city = make_city("x", tags={"culture": 4, "food": 5, "nature": 9})
    assert city_appeal(member, city) == 3 * 4 + 2 * 5


@pytest.mark.parametrize(("nights", "factor"), [(0, 0), (1, 10), (2, 17), (3, 22), (7, 29), (9, 29)])
def test_stop_utility_uses_decay(nights: int, factor: int) -> None:
    member = make_member(weights={"culture": 2})
    city = make_city("x", tags={"culture": 5})
    value = stop_utility(member, city, nights)
    assert value == 10 * factor
    assert type(value) is int


def _round_trip() -> Itinerary:
    # hub (2 nights) -> flight -> bay (3 nights) -> overnight train -> hub: 2 + 3 + 1 = 6 days
    return Itinerary(
        stops=(
            Stop(city="hub", arrive_day=0, nights=2),
            Stop(city="bay", arrive_day=2, nights=3),
            Stop(city="hub", arrive_day=6, nights=0),
        ),
        legs=(
            ChosenLeg(a="hub", b="bay", mode="flight", depart_day=2),
            ChosenLeg(a="bay", b="hub", mode="train", depart_day=5),
        ),
    )


def test_group_utility(small_dataset: Dataset) -> None:
    brief = make_brief()
    it = _round_trip()
    m1, m2 = brief.members
    hub, bay = small_dataset.city("hub"), small_dataset.city("bay")
    expected = (
        stop_utility(m1, hub, 2) + stop_utility(m2, hub, 2) + stop_utility(m1, bay, 3) + stop_utility(m2, bay, 3)
    )
    assert group_utility(brief.members, it, small_dataset) == expected


def test_trip_cost(small_dataset: Dataset) -> None:
    # 2 nights at 2000 + 3 nights at 1500 + flight 5000 + train 1000
    assert trip_cost(_round_trip(), small_dataset) == 4000 + 4500 + 5000 + 1000


def test_valid_itinerary_has_no_errors(small_dataset: Dataset) -> None:
    assert check_itinerary(make_brief(), small_dataset, _round_trip()) == []


def test_day_accounting_mismatch(small_dataset: Dataset) -> None:
    errors = check_itinerary(make_brief(days=7), small_dataset, _round_trip())
    assert any("day-slots" in e for e in errors)


def test_wrong_arrival_after_overnight_leg(small_dataset: Dataset) -> None:
    it = Itinerary(
        stops=(Stop(city="hub", arrive_day=0, nights=1), Stop(city="bay", arrive_day=1, nights=5)),
        legs=(ChosenLeg(a="hub", b="bay", mode="train", depart_day=1),),
    )
    brief = make_brief(end_city="bay")
    assert any("arrives day 1, expected 2" in e for e in check_itinerary(brief, small_dataset, it))


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"start_city": "bay", "candidates": ["hub", "cove"]}, "starts at"),
        ({"members": [make_member(avoid=["bay"]).model_dump()]}, "avoids bay"),
        ({"members": [make_member(must_visit=["cove"]).model_dump()]}, "must visit cove"),
        ({"members": [make_member(max_leg_hours=5.0).model_dump()]}, "takes 8.0h"),
        ({"members": [make_member(budget=10_000).model_dump()]}, "budget"),
        ({"windows": [{"city": "bay", "open_from": 3, "open_until": 6}]}, "time windows"),
        ({"locks": [{"kind": "city", "city": "bay", "include": False}]}, "must be excluded"),
        ({"locks": [{"kind": "city", "city": "cove", "include": True}]}, "must be included"),
        ({"locks": [{"kind": "nights", "city": "bay", "nights": 2}]}, "exactly 2 nights"),
        ({"locks": [{"kind": "leg", "a": "hub", "b": "bay", "mode": "road"}]}, "must be used"),
        ({"candidates": ["cove"]}, "not start, end or a candidate"),
    ],
)
def test_each_rule_is_reported(
    small_dataset: Dataset, overrides: dict[str, object], fragment: str
) -> None:
    errors = check_itinerary(make_brief(**overrides), small_dataset, _round_trip())
    assert any(fragment in e for e in errors), errors


def test_nights_outside_city_bounds(small_dataset: Dataset) -> None:
    it = Itinerary(
        stops=(
            Stop(city="hub", arrive_day=0, nights=0),
            Stop(city="dune", arrive_day=0, nights=4),
            Stop(city="hub", arrive_day=4, nights=0),
        ),
        legs=(
            ChosenLeg(a="hub", b="dune", mode="flight", depart_day=0),
            ChosenLeg(a="dune", b="hub", mode="flight", depart_day=4),
        ),
    )
    errors = check_itinerary(make_brief(days=4), small_dataset, it)
    assert any("outside 1..3" in e for e in errors)


def test_closed_month(small_dataset: Dataset) -> None:
    it = Itinerary(
        stops=(
            Stop(city="hub", arrive_day=0, nights=0),
            Stop(city="dune", arrive_day=0, nights=1),
            Stop(city="elm", arrive_day=1, nights=2),
        ),
        legs=(
            ChosenLeg(a="hub", b="dune", mode="flight", depart_day=0),
            ChosenLeg(a="dune", b="elm", mode="road", depart_day=1),
        ),
    )
    june = make_brief(days=3, end_city="elm", start_date=date(2027, 6, 1))
    january = make_brief(days=3, end_city="elm")
    assert any("closed" in e for e in check_itinerary(june, small_dataset, it))
    assert check_itinerary(january, small_dataset, it) == []


def test_repeat_visit_rejected(small_dataset: Dataset) -> None:
    it = Itinerary(
        stops=(
            Stop(city="hub", arrive_day=0, nights=1),
            Stop(city="bay", arrive_day=1, nights=1),
            Stop(city="hub", arrive_day=2, nights=1),
            Stop(city="bay", arrive_day=3, nights=1),
        ),
        legs=(
            ChosenLeg(a="hub", b="bay", mode="flight", depart_day=1),
            ChosenLeg(a="bay", b="hub", mode="flight", depart_day=2),
            ChosenLeg(a="hub", b="bay", mode="flight", depart_day=3),
        ),
    )
    errors = check_itinerary(make_brief(days=4, end_city="bay"), small_dataset, it)
    assert any("more than once" in e for e in errors)


def test_unknown_leg(small_dataset: Dataset) -> None:
    it = Itinerary(
        stops=(Stop(city="hub", arrive_day=0, nights=2), Stop(city="cove", arrive_day=2, nights=4)),
        legs=(ChosenLeg(a="hub", b="cove", mode="flight", depart_day=2),),
    )
    errors = check_itinerary(make_brief(end_city="cove"), small_dataset, it)
    assert any("no flight leg" in e for e in errors)
