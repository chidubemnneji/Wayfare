"""Greedy utilitarian baseline solver.

The baseline builds a route by insertion and then hands out nights greedily:

1. Start from ``[start_city, end_city]`` (or ``[start_city]`` for a round trip).
2. Insert every *required* city (must-visits, included cities, nights locks and
   locked-leg endpoints), each at the position that keeps the route feasible
   with the most utility, or failing that, the position with the fewest
   missing connections and least travel time.
3. Make every locked leg adjacent in the route.
4. While the route has no feasible itinerary (a missing connection, or stops
   that cannot absorb all the days), insert the optional candidate that fixes
   it best.
5. Repeatedly insert the optional candidate and position that raise group
   utility the most, until no insertion helps.

For a fixed route, :func:`_evaluate` tries two leg choices, fastest (fewest
day-slots, then lowest fare) and cheapest, each adjusted so the stops can hold
the nights that are left. For each, it gives every stop its minimum (or locked)
nights and spends the remaining nights one at a time on the stop with the
highest marginal group utility that the tightest budget still allows. The
better of the two plans wins.

This is a baseline, not an optimiser: it never backtracks, so it can report
``infeasible`` for briefs that do have a solution. Every itinerary it does
return has passed :func:`wayfare.scoring.check_itinerary`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import timedelta

from wayfare.models import (
    Brief,
    ChosenLeg,
    Dataset,
    Itinerary,
    Leg,
    LockCity,
    LockLeg,
    LockNights,
    SolveResult,
    Stop,
    check_brief_against,
)
from wayfare.scoring import NIGHT_DECAY, check_itinerary, city_appeal, group_utility

SOLVER_NAME = "greedy-baseline"
MISSING_LEG_HOURS = 1e6


@dataclass
class _Plan:
    route: tuple[str, ...]
    itinerary: Itinerary
    utility: int


@dataclass
class _Context:
    brief: Brief
    dataset: Dataset
    required: tuple[str, ...]
    optional: tuple[str, ...]
    locked_nights: dict[str, int]
    leg_locks: tuple[LockLeg, ...]
    max_hours: float | None
    budget: int
    appeal: dict[str, int]
    evaluations: int = 0
    _options: dict[tuple[str, str], tuple[Leg, ...]] = field(default_factory=dict)

    @property
    def round_trip(self) -> bool:
        return self.brief.start_city == self.brief.end_city

    def leg_options(self, x: str, y: str) -> tuple[Leg, ...]:
        """Allowed legs between two cities, best first: fewest day-slots, then lowest fare."""
        key = (x, y) if x < y else (y, x)
        if key not in self._options:
            options = list(self.dataset.legs_between(x, y))
            if self.max_hours is not None:
                options = [leg for leg in options if leg.hours <= self.max_hours]
            for lock in self.leg_locks:
                if {lock.a, lock.b} == set(key) and lock.mode is not None:
                    options = [leg for leg in options if leg.mode == lock.mode]
            options.sort(key=lambda leg: (leg.day_cost, leg.cost, leg.hours, leg.mode.value))
            self._options[key] = tuple(options)
        return self._options[key]

    def is_closing_stop(self, route: tuple[str, ...], i: int) -> bool:
        """The final return to the start city of a round trip; it never takes nights."""
        return self.round_trip and i == len(route) - 1 and i > 0


def _build_context(brief: Brief, dataset: Dataset) -> tuple[_Context | None, str]:
    banned: set[str] = set()
    required: set[str] = set()
    for m in brief.members:
        banned |= m.avoid
        required |= m.must_visit
    locked_nights: dict[str, int] = {}
    leg_locks: list[LockLeg] = []
    for lock in brief.locks:
        if isinstance(lock, LockCity):
            (required if lock.include else banned).add(lock.city)
        elif isinstance(lock, LockNights):
            if locked_nights.get(lock.city, lock.nights) != lock.nights:
                return None, f"conflicting nights locks for {lock.city}"
            locked_nights[lock.city] = lock.nights
            required.add(lock.city)
        else:
            leg_locks.append(lock)
            required |= {lock.a, lock.b}

    if brief.start_city in banned or brief.end_city in banned:
        return None, "start or end city is avoided or excluded"
    clash = sorted(required & banned)
    if clash:
        return None, f"cities both required and avoided/excluded: {clash}"

    ends = {brief.start_city, brief.end_city}
    hours = [m.max_leg_hours for m in brief.members if m.max_leg_hours is not None]
    appeal = {
        c: sum(city_appeal(m, dataset.city(c)) for m in brief.members) for c in sorted(brief.cities)
    }
    ctx = _Context(
        brief=brief,
        dataset=dataset,
        required=tuple(sorted(required - ends)),
        optional=tuple(sorted(set(brief.candidates) - banned - required - ends)),
        locked_nights=locked_nights,
        leg_locks=tuple(leg_locks),
        max_hours=min(hours) if hours else None,
        budget=min(m.budget for m in brief.members),
        appeal=appeal,
    )
    return ctx, ""


# ---------------------------------------------------------------------------
# Route helpers
# ---------------------------------------------------------------------------


def _insertions(route: tuple[str, ...], city: str) -> list[tuple[str, ...]]:
    if len(route) == 1:
        return [(route[0], city, route[0])]
    return [route[:p] + (city,) + route[p:] for p in range(1, len(route))]


def _adjacent(route: tuple[str, ...], a: str, b: str) -> bool:
    return any({x, y} == {a, b} for x, y in zip(route, route[1:]))


def _locks_adjacent(ctx: _Context, route: tuple[str, ...]) -> bool:
    return all(_adjacent(route, lock.a, lock.b) for lock in ctx.leg_locks)


def _missing_hops(ctx: _Context, route: tuple[str, ...]) -> int:
    return sum(1 for x, y in zip(route, route[1:]) if not ctx.leg_options(x, y))


def _travel_hours(ctx: _Context, route: tuple[str, ...]) -> float:
    total = 0.0
    for x, y in zip(route, route[1:]):
        options = ctx.leg_options(x, y)
        total += options[0].hours if options else MISSING_LEG_HOURS
    return total


def _night_bounds(ctx: _Context, route: tuple[str, ...]) -> tuple[int, int]:
    """Fewest and most nights the stops of a route can hold."""
    lo = hi = 0
    last = len(route) - 1
    for i, c in enumerate(route):
        if ctx.is_closing_stop(route, i):
            continue
        city = ctx.dataset.city(c)
        if c in ctx.locked_nights:
            lo += ctx.locked_nights[c]
            hi += ctx.locked_nights[c]
        elif len(route) == 1 or 0 < i < last:
            lo += city.min_nights
            hi += city.max_nights
        else:
            hi += city.max_nights
    return lo, hi


def _choose_legs(ctx: _Context, route: tuple[str, ...], *, cheap: bool = False) -> list[Leg] | None:
    """Pick one leg per hop, or None if a hop has no allowed leg.

    The fast strategy prefers legs that cost no day-slot; the cheap strategy
    prefers the lowest fare. Either way, hops are then switched (cheapest switch
    first) between day-costing and same-day legs until the stops can hold the
    nights that are left, where that is possible.
    """
    options = [ctx.leg_options(x, y) for x, y in zip(route, route[1:])]
    if any(not o for o in options):
        return None
    if cheap:
        legs = [min(o, key=lambda leg: (leg.cost, leg.day_cost, leg.hours, leg.mode.value)) for o in options]
    else:
        legs = [o[0] for o in options]
    lo, hi = _night_bounds(ctx, route)
    nights = ctx.brief.days - sum(leg.day_cost for leg in legs)
    if nights > hi:
        want, count = 1, nights - hi  # too many nights: use more day-costing legs
    elif nights < lo:
        want, count = 0, lo - nights  # too few nights: use more same-day legs
    else:
        return legs
    switches: list[tuple[int, int, Leg]] = []
    for i, o in enumerate(options):
        alternatives = [leg for leg in o if leg.day_cost == want]
        if legs[i].day_cost != want and alternatives:
            alt = min(alternatives, key=lambda leg: (leg.cost, leg.hours, leg.mode.value))
            switches.append((alt.cost - legs[i].cost, i, alt))
    for _, i, alt in sorted(switches, key=lambda s: (s[0], s[1]))[:count]:
        legs[i] = alt
    return legs


def _night_gap(ctx: _Context, route: tuple[str, ...]) -> int:
    """How far the route is from having the right number of nights (0 means it fits)."""
    legs = _choose_legs(ctx, route)
    day_cost = sum(leg.day_cost for leg in legs) if legs is not None else 0
    lo, hi = _night_bounds(ctx, route)
    nights = ctx.brief.days - day_cost
    return max(0, nights - hi, lo - nights)


def _timing_ok(ctx: _Context, stops: list[Stop]) -> bool:
    """Seasonal closures and time windows."""
    brief = ctx.brief
    for s in stops:
        city = ctx.dataset.city(s.city)
        for k in range(s.nights):
            if (brief.start_date + timedelta(days=s.arrive_day + k)).month in city.closed_months:
                return False
        spans = [(w.open_from, w.open_until) for w in brief.windows if w.city == s.city]
        if spans and not any(lo <= s.arrive_day and s.arrive_day + s.nights <= hi for lo, hi in spans):
            return False
    return True


# ---------------------------------------------------------------------------
# Evaluating one route
# ---------------------------------------------------------------------------


def _evaluate(ctx: _Context, route: tuple[str, ...]) -> _Plan | None:
    """Turn a route into the best itinerary this greedy rule finds, or None.

    Tries the fast and the cheap leg choices and keeps the better result, so a
    tight budget can still be met with slower, cheaper legs.
    """
    ctx.evaluations += 1
    best: _Plan | None = None
    tried: list[list[Leg]] = []
    for cheap in (False, True):
        legs = _choose_legs(ctx, route, cheap=cheap)
        if legs is None:
            return None
        if legs in tried:
            continue
        tried.append(legs)
        plan = _plan_with_legs(ctx, route, legs)
        if plan is not None and (best is None or plan.utility > best.utility):
            best = plan
    return best


def _plan_with_legs(ctx: _Context, route: tuple[str, ...], legs: list[Leg]) -> _Plan | None:
    """Allocate nights greedily for a route with fixed legs."""
    brief, dataset = ctx.brief, ctx.dataset
    nights_available = brief.days - sum(leg.day_cost for leg in legs)
    if nights_available < 0:
        return None

    last = len(route) - 1
    cities = [dataset.city(c) for c in route]
    nights = [0] * len(route)
    fixed = [False] * len(route)
    for i, c in enumerate(route):
        if ctx.is_closing_stop(route, i):
            fixed[i] = True
        elif c in ctx.locked_nights:
            nights[i] = ctx.locked_nights[c]
            fixed[i] = True
        elif 0 < i < last:
            nights[i] = cities[i].min_nights
    if len(route) == 1:
        if route[0] in ctx.locked_nights and ctx.locked_nights[route[0]] != nights_available:
            return None
        if not cities[0].min_nights <= nights_available <= cities[0].max_nights:
            return None
        nights[0] = nights_available
    remaining = nights_available - sum(nights)
    if remaining < 0:
        return None

    cost = sum(leg.cost for leg in legs) + sum(c.nightly_cost * n for c, n in zip(cities, nights))
    if cost > ctx.budget:
        return None

    # Cheapest night any open stop could take: used to keep enough budget for the nights still to fill.
    open_costs = [c.nightly_cost for i, c in enumerate(cities) if not fixed[i]]
    cheapest_night = min(open_costs) if open_costs else 0

    while remaining > 0:
        best: tuple[int, int, int, int] | None = None  # (gain, -extra cost, -index, step)
        for i, city in enumerate(cities):
            if fixed[i] or nights[i] >= city.max_nights:
                continue
            # An endpoint going from 0 nights has to jump straight to its minimum stay.
            step = city.min_nights if nights[i] == 0 else 1
            extra = city.nightly_cost * step
            reserve = (remaining - step) * cheapest_night
            if step > remaining or cost + extra + reserve > ctx.budget:
                continue
            n = nights[i]
            gain = ctx.appeal[city.id] * (sum(NIGHT_DECAY[: n + step]) - sum(NIGHT_DECAY[:n]))
            key = (gain, -extra, -i, step)
            if best is None or key > best:
                best = key
        if best is None:
            return None
        i, step = -best[2], best[3]
        nights[i] += step
        cost += cities[i].nightly_cost * step
        remaining -= step

    stops: list[Stop] = []
    chosen: list[ChosenLeg] = []
    day = 0
    for i, c in enumerate(route):
        stops.append(Stop(city=c, arrive_day=day, nights=nights[i]))
        day += nights[i]
        if i < last:
            chosen.append(ChosenLeg(a=c, b=route[i + 1], mode=legs[i].mode, depart_day=day))
            day += legs[i].day_cost

    if not _timing_ok(ctx, stops):
        return None
    itinerary = Itinerary(stops=tuple(stops), legs=tuple(chosen))
    return _Plan(route, itinerary, group_utility(brief.members, itinerary, dataset))


# ---------------------------------------------------------------------------
# Construction phases
# ---------------------------------------------------------------------------


def _best_insertion(
    ctx: _Context, route: tuple[str, ...], city: str, *, keep_locks: bool = False
) -> _Plan | None:
    best: _Plan | None = None
    for candidate in _insertions(route, city):
        if keep_locks and not _locks_adjacent(ctx, candidate):
            continue
        plan = _evaluate(ctx, candidate)
        if plan is not None and (best is None or plan.utility > best.utility):
            best = plan
    return best


def _insert_required(ctx: _Context, route: tuple[str, ...], city: str) -> tuple[str, ...]:
    plan = _best_insertion(ctx, route, city)
    if plan is not None:
        return plan.route
    # No feasible position yet: keep connections and travel time down, and let repair finish.
    return min(
        _insertions(route, city),
        key=lambda r: (_missing_hops(ctx, r), _travel_hours(ctx, r)),
    )


def _place_leg_lock(ctx: _Context, route: tuple[str, ...], lock: LockLeg) -> tuple[str, ...]:
    if _adjacent(route, lock.a, lock.b):
        return route
    ends = {ctx.brief.start_city, ctx.brief.end_city}
    # Move whichever endpoint is free to move next to the other one.
    for mover in (lock.b, lock.a):
        if mover in ends:
            continue
        base = tuple(c for c in route if c != mover)
        options = [r for r in _insertions(base, mover) if _adjacent(r, lock.a, lock.b)]
        feasible = [plan for plan in (_evaluate(ctx, r) for r in options) if plan is not None]
        if feasible:
            return max(feasible, key=lambda plan: plan.utility).route
        if options:
            return options[0]
    return route


def _repair(ctx: _Context, route: tuple[str, ...]) -> _Plan | None:
    """Insert optional cities until the route has a feasible itinerary (or none are left).

    Each step takes an insertion that is feasible outright (highest utility) if
    there is one; otherwise the one with the fewest missing connections, then
    the smallest night gap, then the highest group appeal.
    """
    while True:
        plan = _evaluate(ctx, route)
        if plan is not None:
            return plan
        best_key: tuple[int, int, int, int] | None = None
        best_route: tuple[str, ...] | None = None
        for city in ctx.optional:
            if city in route:
                continue
            for candidate in _insertions(route, city):
                if not _locks_adjacent(ctx, candidate):
                    continue
                attempt = _evaluate(ctx, candidate)
                if attempt is not None:
                    key = (1, attempt.utility, 0, 0)
                else:
                    key = (
                        0,
                        -_missing_hops(ctx, candidate),
                        -_night_gap(ctx, candidate),
                        ctx.appeal[city],
                    )
                if best_key is None or key > best_key:
                    best_key, best_route = key, candidate
        if best_route is None:
            return None
        route = best_route


def _infeasible(brief: Brief, started: float, reason: str, evaluations: int = 0) -> SolveResult:
    return SolveResult(
        brief_id=brief.id,
        status="infeasible",
        elapsed_ms=int((time.perf_counter() - started) * 1000),
        solver=SOLVER_NAME,
        diagnostics={"reason": reason, "evaluations": evaluations},
    )


def solve_baseline(brief: Brief, dataset: Dataset) -> SolveResult:
    """Greedy utilitarian baseline. Returns ``feasible`` with an itinerary, or ``infeasible``."""
    started = time.perf_counter()
    problems = check_brief_against(brief, dataset)
    if problems:
        return _infeasible(brief, started, "; ".join(problems))
    ctx, reason = _build_context(brief, dataset)
    if ctx is None:
        return _infeasible(brief, started, reason)

    route: tuple[str, ...] = (brief.start_city,) if ctx.round_trip else (brief.start_city, brief.end_city)
    for city in ctx.required:
        route = _insert_required(ctx, route, city)
    for lock in ctx.leg_locks:
        route = _place_leg_lock(ctx, route, lock)

    plan = _repair(ctx, route)
    if plan is None:
        return _infeasible(brief, started, "greedy construction found no feasible itinerary", ctx.evaluations)

    while True:
        best: _Plan | None = None
        for city in ctx.optional:
            if city in plan.route:
                continue
            candidate = _best_insertion(ctx, plan.route, city, keep_locks=True)
            if candidate is None or candidate.utility <= plan.utility:
                continue
            if best is None or candidate.utility > best.utility:
                best = candidate
        if best is None:
            break
        plan = best

    errors = check_itinerary(brief, dataset, plan.itinerary)
    if errors:
        return _infeasible(brief, started, "; ".join(errors), ctx.evaluations)
    return SolveResult(
        brief_id=brief.id,
        status="feasible",
        itinerary=plan.itinerary,
        objective=plan.utility,
        elapsed_ms=int((time.perf_counter() - started) * 1000),
        solver=SOLVER_NAME,
        diagnostics={"evaluations": ctx.evaluations, "stops": len(plan.itinerary.stops)},
    )
