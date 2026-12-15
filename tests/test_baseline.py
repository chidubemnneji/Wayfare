from __future__ import annotations

import itertools
from collections.abc import Iterator
from datetime import date

import pytest

from tests.conftest import make_brief, make_member
from wayfare.baseline import solve_baseline
from wayfare.generator import generate_brief
from wayfare.models import Brief, ChosenLeg, Dataset, Itinerary, Mode, Stop
from wayfare.scoring import check_itinerary, group_utility, trip_cost


def _assert_valid(brief: Brief, dataset: Dataset) -> Itinerary:
    result = solve_baseline(brief, dataset)
    assert result.status == "feasible", result.diagnostics
    assert result.itinerary is not None
    assert check_itinerary(brief, dataset, result.itinerary) == []
    assert result.objective == group_utility(brief.members, result.itinerary, dataset)
    return result.itinerary


def _modes(it: Itinerary) -> dict[frozenset[str], Mode]:
    return {frozenset({leg.a, leg.b}): leg.mode for leg in it.legs}


def test_basic_round_trip(small_dataset: Dataset) -> None:
    brief = make_brief()
    it = _assert_valid(brief, small_dataset)
    assert it.stops[0].city == "hub" and it.stops[-1].city == "hub"
    assert it.end_day == brief.days


def test_one_way_trip(small_dataset: Dataset) -> None:
    it = _assert_valid(make_brief(end_city="cove", candidates=["bay", "dune"]), small_dataset)
    assert it.stops[-1].city == "cove"


def test_result_metadata(small_dataset: Dataset) -> None:
    result = solve_baseline(make_brief(), small_dataset)
    assert result.brief_id == "toy"
    assert result.solver == "greedy-baseline"
    assert result.elapsed_ms >= 0
    assert type(result.objective) is int


def test_respects_avoid(small_dataset: Dataset) -> None:
    members = [make_member("m1", avoid=["bay"]).model_dump(), make_member("m2").model_dump()]
    it = _assert_valid(make_brief(members=members), small_dataset)
    assert "bay" not in {s.city for s in it.stops}


def test_respects_must_visit(small_dataset: Dataset) -> None:
    members = [make_member("m1", must_visit=["cove"], weights={"nature": 5}).model_dump()]
    it = _assert_valid(make_brief(members=members, days=7), small_dataset)
    assert "cove" in {s.city for s in it.stops}


def test_dead_end_must_visit_on_a_round_trip_is_infeasible(small_dataset: Dataset) -> None:
    # elm only connects to dune, and a round trip may not pass through dune twice.
    members = [make_member("m1", must_visit=["elm"]).model_dump()]
    assert solve_baseline(make_brief(members=members, days=7), small_dataset).status == "infeasible"


def test_must_visit_reached_through_another_city(small_dataset: Dataset) -> None:
    # elm only connects to dune, so the route has to pass through dune.
    members = [make_member("m1", must_visit=["elm"]).model_dump()]
    brief = make_brief(members=members, end_city="elm", candidates=["bay", "dune"], days=4)
    it = _assert_valid(brief, small_dataset)
    assert [s.city for s in it.stops][-2:] == ["dune", "elm"]


def test_max_leg_hours_rules_out_the_train(small_dataset: Dataset) -> None:
    # hub and bay hold at most 4 nights each, so 9 days need the overnight train.
    brief = make_brief(days=9, candidates=["bay"], end_city="bay")
    it = _assert_valid(brief, small_dataset)
    assert _modes(it)[frozenset({"hub", "bay"})] == Mode.train
    banned = make_brief(
        days=9,
        candidates=["bay"],
        end_city="bay",
        members=[make_member(max_leg_hours=4.0).model_dump()],
    )
    assert solve_baseline(banned, small_dataset).status == "infeasible"


def test_nights_lock(small_dataset: Dataset) -> None:
    it = _assert_valid(make_brief(locks=[{"kind": "nights", "city": "cove", "nights": 3}]), small_dataset)
    assert {s.city: s.nights for s in it.stops}["cove"] == 3


def test_city_exclude_lock(small_dataset: Dataset) -> None:
    it = _assert_valid(make_brief(locks=[{"kind": "city", "city": "bay", "include": False}]), small_dataset)
    assert "bay" not in {s.city for s in it.stops}


def test_leg_lock_with_mode(small_dataset: Dataset) -> None:
    brief = make_brief(days=7, locks=[{"kind": "leg", "a": "hub", "b": "bay", "mode": "train"}])
    it = _assert_valid(brief, small_dataset)
    assert _modes(it)[frozenset({"hub", "bay"})] == Mode.train


def test_leg_lock_between_candidates(small_dataset: Dataset) -> None:
    brief = make_brief(days=7, locks=[{"kind": "leg", "a": "dune", "b": "cove"}])
    it = _assert_valid(brief, small_dataset)
    assert frozenset({"dune", "cove"}) in _modes(it)


def test_closed_city_is_skipped(small_dataset: Dataset) -> None:
    june = make_brief(start_date=date(2027, 6, 1), days=8)
    it = _assert_valid(june, small_dataset)
    assert "elm" not in {s.city for s in it.stops if s.nights > 0}


def test_time_window(small_dataset: Dataset) -> None:
    brief = make_brief(windows=[{"city": "bay", "open_from": 3, "open_until": 6}])
    it = _assert_valid(brief, small_dataset)
    for s in it.stops:
        if s.city == "bay":
            assert 3 <= s.arrive_day and s.arrive_day + s.nights <= 6


def test_budget_shapes_the_trip(small_dataset: Dataset) -> None:
    rich = _assert_valid(make_brief(members=[make_member().model_dump()]), small_dataset)
    assert trip_cost(rich, small_dataset) > 8_000
    # 8,000p only covers the overnight train both ways plus four nights in bay.
    cheap = _assert_valid(make_brief(members=[make_member(budget=8_000).model_dump()]), small_dataset)
    assert trip_cost(cheap, small_dataset) <= 8_000
    assert {leg.mode for leg in cheap.legs} == {Mode.train}
    broke = make_brief(members=[make_member(budget=1_000).model_dump()])
    assert solve_baseline(broke, small_dataset).status == "infeasible"


@pytest.mark.parametrize(
    "overrides",
    [
        {"members": [make_member(avoid=["hub"]).model_dump()]},
        {"locks": [{"kind": "city", "city": "hub", "include": False}]},
        {"members": [make_member(must_visit=["bay"]).model_dump()], "locks": [{"kind": "city", "city": "bay", "include": False}]},
        {
            "locks": [
                {"kind": "nights", "city": "bay", "nights": 1},
                {"kind": "nights", "city": "bay", "nights": 2},
            ]
        },
        {"days": 21, "candidates": ["bay"]},
        {"candidates": ["bay", "atlantis"]},
    ],
)
def test_infeasible_briefs(small_dataset: Dataset, overrides: dict[str, object]) -> None:
    result = solve_baseline(make_brief(**overrides), small_dataset)
    assert result.status == "infeasible"
    assert result.itinerary is None
    assert "reason" in result.diagnostics


def test_deterministic(dataset: Dataset) -> None:
    brief = generate_brief(5, "lns", dataset)
    a, b = solve_baseline(brief, dataset), solve_baseline(brief, dataset)
    assert a.status == b.status
    assert a.itinerary == b.itinerary
    assert a.objective == b.objective


@pytest.mark.parametrize("profile", ["tiny", "exact", "lns"])
def test_every_feasible_answer_checks_out(dataset: Dataset, profile: str) -> None:
    feasible = 0
    for seed in range(40):
        brief = generate_brief(seed, profile, dataset)
        result = solve_baseline(brief, dataset)
        if result.status == "feasible":
            feasible += 1
            assert result.itinerary is not None
            assert check_itinerary(brief, dataset, result.itinerary) == []
            assert result.objective == group_utility(brief.members, result.itinerary, dataset)
    assert feasible >= 10


# --- Comparison with exhaustive search on tiny briefs ------------------------


def _compositions(total: int, parts: int) -> Iterator[tuple[int, ...]]:
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in _compositions(total - first, parts - 1):
            yield (first, *rest)


def _brute_force_best(brief: Brief, dataset: Dataset) -> int | None:
    """Best utility over every route of up to four intermediate stops (tiny briefs only)."""
    best: int | None = None
    start, end = brief.start_city, brief.end_city
    middle = [c for c in brief.candidates if c not in (start, end)]
    for k in range(min(4, len(middle)) + 1):
        for mid in itertools.permutations(middle, k):
            route = (start,) if start == end and k == 0 else (start, *mid, end)
            options = [dataset.legs_between(x, y) for x, y in zip(route, route[1:])]
            if any(not o for o in options):
                continue
            for legs in itertools.product(*options):
                nights_total = brief.days - sum(leg.day_cost for leg in legs)
                if nights_total < 0:
                    continue
                for nights in _compositions(nights_total, len(route)):
                    stops, chosen, day = [], [], 0
                    for i, city in enumerate(route):
                        stops.append(Stop(city=city, arrive_day=day, nights=nights[i]))
                        day += nights[i]
                        if i < len(route) - 1:
                            chosen.append(ChosenLeg(a=city, b=route[i + 1], mode=legs[i].mode, depart_day=day))
                            day += legs[i].day_cost
                    it = Itinerary(stops=tuple(stops), legs=tuple(chosen))
                    if not check_itinerary(brief, dataset, it):
                        value = group_utility(brief.members, it, dataset)
                        best = value if best is None else max(best, value)
    return best


def test_baseline_against_exhaustive_search(dataset: Dataset) -> None:
    solvable = found = 0
    for seed in range(25):
        brief = generate_brief(seed, "tiny", dataset)
        optimum = _brute_force_best(brief, dataset)
        result = solve_baseline(brief, dataset)
        if optimum is None:
            assert result.status == "infeasible"
            continue
        solvable += 1
        if result.status == "feasible":
            found += 1
            assert result.objective is not None and result.objective <= optimum
    assert solvable >= 10
    assert found >= solvable - 2
