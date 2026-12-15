from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from tests.conftest import FX, make_brief, make_city, make_member
from wayfare.models import (
    Brief,
    ChosenLeg,
    Dataset,
    Itinerary,
    Leg,
    LockCity,
    LockLeg,
    LockNights,
    Mode,
    SolveResult,
    Stop,
    TimeWindow,
    check_brief_against,
)

# --- City ------------------------------------------------------------------


def test_city_valid() -> None:
    city = make_city("delhi", closed_months=[6], best_months=[11])
    assert city.closed_months == frozenset({6})
    assert city.hub is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"min_nights": 0},
        {"max_nights": 8},
        {"min_nights": 3, "max_nights": 2},
        {"nightly_cost": -1},
        {"nightly_cost": 10.5},
        {"tags": {"culture": 11}},
        {"tags": {"shopping": 3}},
        {"closed_months": [13]},
        {"closed_months": [1, 2], "best_months": [2, 3]},
        {"lat": 91.0},
        {"population": 5},
    ],
)
def test_city_rejects_bad_fields(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        make_city("x", **overrides)


def test_city_id_must_be_a_slug() -> None:
    with pytest.raises(ValidationError):
        make_city("New Delhi")


def test_models_are_frozen() -> None:
    city = make_city("x")
    with pytest.raises(ValidationError):
        city.nightly_cost = 5  # type: ignore[misc]


# --- Leg -------------------------------------------------------------------


def test_leg_normalises_endpoint_order() -> None:
    leg = Leg(a="zeta", b="alpha", mode="road", hours=2.0, cost=100)
    assert (leg.a, leg.b) == ("alpha", "zeta")
    assert leg.connects("zeta", "alpha")


@pytest.mark.parametrize(
    ("hours", "overnight", "expected"),
    [(6.0, False, 0), (6.5, False, 1), (1.0, True, 1), (0.5, False, 0)],
)
def test_leg_day_cost(hours: float, overnight: bool, expected: int) -> None:
    leg = Leg(a="a", b="b", mode="train", hours=hours, cost=0, overnight=overnight)
    assert leg.day_cost == expected


@pytest.mark.parametrize(
    "fields",
    [
        {"a": "a", "b": "a", "mode": "road", "hours": 1, "cost": 1},
        {"a": "a", "b": "b", "mode": "road", "hours": 0, "cost": 1},
        {"a": "a", "b": "b", "mode": "boat", "hours": 1, "cost": 1},
        {"a": "a", "b": "b", "mode": "road", "hours": 1, "cost": 1.0},
        {"a": "a", "b": "b", "mode": "road", "hours": 1, "cost": 1, "source": "guess"},
    ],
)
def test_leg_rejects_bad_fields(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Leg.model_validate(fields)


# --- Dataset ---------------------------------------------------------------


def _dataset(**overrides: object) -> Dataset:
    fields: dict[str, object] = {
        "version": "t",
        "cities": [make_city("a"), make_city("b"), make_city("c", country="NP")],
        "legs": [Leg(a="a", b="b", mode="road", hours=1, cost=1)],
        "fx_per_gbp": FX,
    }
    fields.update(overrides)
    return Dataset.model_validate(fields)


def test_dataset_helpers() -> None:
    ds = _dataset()
    assert ds.city("a").id == "a"
    assert ds.legs_between("b", "a") == ds.legs_between("a", "b")
    assert len(ds.legs_between("a", "b")) == 1
    assert ds.legs_between("a", "c") == ()
    assert ds.neighbours("a") == ("b",)
    assert ds.neighbours("c") == ()
    assert [c.id for c in ds.cities_in("NP")] == ["c"]
    with pytest.raises(KeyError):
        ds.city("nowhere")


@pytest.mark.parametrize(
    "overrides",
    [
        {"cities": [make_city("a"), make_city("a")]},
        {"legs": [Leg(a="a", b="zz", mode="road", hours=1, cost=1)]},
        {
            "legs": [
                Leg(a="a", b="b", mode="road", hours=1, cost=1),
                Leg(a="b", b="a", mode="road", hours=2, cost=1),
            ]
        },
        {"fx_per_gbp": {"GBP": "1", "INR": "110", "NPR": "176"}},
        {"fx_per_gbp": {**FX, "INR": "lots"}},
        {"fx_per_gbp": {**FX, "INR": "-5"}},
        {"fx_per_gbp": {**FX, "GBP": "2"}},
    ],
)
def test_dataset_rejects_bad_structure(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _dataset(**overrides)


# --- Member, windows, locks -------------------------------------------------


def test_member_needs_a_positive_weight() -> None:
    with pytest.raises(ValidationError):
        make_member(weights={"culture": 0, "food": 0})


def test_member_must_visit_and_avoid_are_disjoint() -> None:
    with pytest.raises(ValidationError):
        make_member(must_visit=["bay"], avoid=["bay"])


def test_member_rejects_negative_budget_and_bad_hours() -> None:
    with pytest.raises(ValidationError):
        make_member(budget=-1)
    with pytest.raises(ValidationError):
        make_member(max_leg_hours=0)


def test_time_window_order() -> None:
    TimeWindow(city="bay", open_from=0, open_until=1)
    with pytest.raises(ValidationError):
        TimeWindow(city="bay", open_from=2, open_until=2)
    with pytest.raises(ValidationError):
        TimeWindow(city="bay", open_from=-1, open_until=2)


def test_locks_parse_by_kind() -> None:
    brief = make_brief(
        locks=[
            {"kind": "city", "city": "bay", "include": True},
            {"kind": "nights", "city": "cove", "nights": 2},
            {"kind": "leg", "a": "hub", "b": "bay", "mode": "train"},
        ]
    )
    assert isinstance(brief.locks[0], LockCity)
    assert isinstance(brief.locks[1], LockNights)
    assert isinstance(brief.locks[2], LockLeg)
    assert brief.locks[2].mode == Mode.train
    with pytest.raises(ValidationError):
        make_brief(locks=[{"kind": "mood", "city": "bay"}])
    with pytest.raises(ValidationError):
        make_brief(locks=[{"kind": "nights", "city": "bay", "nights": 0}])


# --- Brief -----------------------------------------------------------------


def test_brief_round_trips_through_json() -> None:
    brief = make_brief(
        windows=[{"city": "bay", "open_from": 1, "open_until": 4}],
        locks=[{"kind": "leg", "a": "hub", "b": "dune"}],
    )
    again = Brief.model_validate_json(brief.model_dump_json())
    assert again == brief


@pytest.mark.parametrize(
    "overrides",
    [
        {"days": 1},
        {"days": 22},
        {"candidates": ["bay", "bay"]},
        {"members": []},
        {"members": [make_member("m1").model_dump(), make_member("m1").model_dump()]},
        {"members": [make_member("m1", must_visit=["paris"]).model_dump()]},
        {"windows": [{"city": "bay", "open_from": 0, "open_until": 7}]},
        {"windows": [{"city": "nowhere", "open_from": 0, "open_until": 2}]},
        {"locks": [{"kind": "city", "city": "nowhere", "include": True}]},
        {"locks": [{"kind": "nights", "city": "bay", "nights": 9}]},
        {"start_city": "Hub"},
    ],
)
def test_brief_rejects_structural_problems(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        make_brief(**overrides)


def test_brief_accepts_semantically_infeasible_requests() -> None:
    # Four must-visit cities in two days cannot work, but that is for a solver to find out.
    member = make_member(must_visit=["bay", "cove", "dune", "elm"])
    brief = make_brief(days=2, members=[member.model_dump()])
    assert brief.days == 2


def test_check_brief_against(small_dataset: Dataset) -> None:
    assert check_brief_against(make_brief(), small_dataset) == []
    unknown = make_brief(candidates=["bay", "atlantis"])
    assert check_brief_against(unknown, small_dataset) == ["unknown city 'atlantis'"]
    no_leg = make_brief(locks=[{"kind": "leg", "a": "hub", "b": "elm"}])
    assert len(check_brief_against(no_leg, small_dataset)) == 1
    wrong_mode = make_brief(locks=[{"kind": "leg", "a": "hub", "b": "dune", "mode": "train"}])
    assert len(check_brief_against(wrong_mode, small_dataset)) == 1
    right_mode = make_brief(locks=[{"kind": "leg", "a": "bay", "b": "hub", "mode": "train"}])
    assert check_brief_against(right_mode, small_dataset) == []


# --- Itinerary and SolveResult ----------------------------------------------


def _itinerary(**overrides: object) -> Itinerary:
    fields: dict[str, object] = {
        "stops": [
            Stop(city="hub", arrive_day=0, nights=1),
            Stop(city="bay", arrive_day=2, nights=2),
        ],
        "legs": [ChosenLeg(a="hub", b="bay", mode="train", depart_day=1)],
    }
    fields.update(overrides)
    return Itinerary.model_validate(fields)


def test_itinerary_valid_chain() -> None:
    it = _itinerary()
    assert it.end_day == 4


@pytest.mark.parametrize(
    "overrides",
    [
        {"stops": []},
        {"legs": []},
        {"legs": [ChosenLeg(a="bay", b="hub", mode="train", depart_day=1)]},
        {"legs": [ChosenLeg(a="hub", b="bay", mode="train", depart_day=0)]},
        {
            "stops": [
                Stop(city="hub", arrive_day=0, nights=1),
                Stop(city="bay", arrive_day=5, nights=2),
            ]
        },
        {
            "stops": [Stop(city="hub", arrive_day=1, nights=1)],
            "legs": [],
        },
    ],
)
def test_itinerary_rejects_broken_chains(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _itinerary(**overrides)


def test_solve_result_consistency() -> None:
    SolveResult(brief_id="b", status="infeasible", elapsed_ms=0, solver="s")
    SolveResult(
        brief_id="b", status="feasible", itinerary=_itinerary(), objective=3, elapsed_ms=1, solver="s"
    )
    with pytest.raises(ValidationError):
        SolveResult(brief_id="b", status="feasible", elapsed_ms=0, solver="s")
    with pytest.raises(ValidationError):
        SolveResult(
            brief_id="b", status="infeasible", itinerary=_itinerary(), elapsed_ms=0, solver="s"
        )


def test_start_date_parses_iso() -> None:
    assert make_brief(start_date="2027-03-01").start_date == date(2027, 3, 1)
