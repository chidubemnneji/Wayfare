"""Day accounting, integer scoring and itinerary feasibility checks.

Day accounting
--------------
A trip has ``days`` day-slots numbered ``0 .. days - 1``. It starts at
``start_city`` on day 0 and ends at ``end_city``. A stop with ``n`` nights takes
``n`` day-slots; a leg with ``day_cost == 1`` (overnight, or longer than 6h)
takes one day-slot; shorter legs take none. A feasible itinerary satisfies::

    sum(stop.nights) + sum(leg.day_cost) == days

Scores are integers throughout; there are no floats in utility or money.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import timedelta

from wayfare.models import (
    Brief,
    ChosenLeg,
    City,
    Dataset,
    Itinerary,
    Leg,
    LockCity,
    LockLeg,
    LockNights,
    Member,
)

NIGHT_DECAY: tuple[int, ...] = (10, 7, 5, 3, 2, 1, 1)
"""Weight of the 1st, 2nd, ... night in a city. Later nights are worth less."""


def city_appeal(member: Member, city: City) -> int:
    """How much one member likes one city: sum over tags of ``weight * city_score``."""
    return sum(weight * city.tags.get(tag, 0) for tag, weight in member.weights.items())


def night_factor(nights: int) -> int:
    return sum(NIGHT_DECAY[:nights])


def stop_utility(member: Member, city: City, nights: int) -> int:
    """Utility of ``nights`` nights in ``city`` for one member."""
    return city_appeal(member, city) * night_factor(nights)


def group_utility(members: Iterable[Member], itinerary: Itinerary, dataset: Dataset) -> int:
    """Utilitarian objective: total stop utility over every member and every stop."""
    members = tuple(members)
    total = 0
    for stop in itinerary.stops:
        city = dataset.city(stop.city)
        for member in members:
            total += stop_utility(member, city, stop.nights)
    return total


def resolve_leg(chosen: ChosenLeg, dataset: Dataset) -> Leg | None:
    """Find the dataset leg a chosen leg refers to (same endpoints and mode)."""
    for leg in dataset.legs_between(chosen.a, chosen.b):
        if leg.mode == chosen.mode:
            return leg
    return None


def trip_cost(itinerary: Itinerary, dataset: Dataset) -> int:
    """Per-person cost in pence: nightly costs plus leg fares."""
    cost = sum(dataset.city(s.city).nightly_cost * s.nights for s in itinerary.stops)
    for chosen in itinerary.legs:
        leg = resolve_leg(chosen, dataset)
        if leg is None:
            raise KeyError(f"no {chosen.mode} leg between {chosen.a} and {chosen.b}")
        cost += leg.cost
    return cost


def check_itinerary(brief: Brief, dataset: Dataset, itinerary: Itinerary) -> list[str]:
    """Return every rule the itinerary breaks for this brief (empty list means feasible)."""
    errors: list[str] = []
    stops = itinerary.stops

    # Endpoints and known cities.
    if stops[0].city != brief.start_city:
        errors.append(f"itinerary starts at {stops[0].city}, brief starts at {brief.start_city}")
    if stops[-1].city != brief.end_city:
        errors.append(f"itinerary ends at {stops[-1].city}, brief ends at {brief.end_city}")
    unknown = [s.city for s in stops if not dataset.has_city(s.city)]
    if unknown:
        return errors + [f"unknown cities: {unknown}"]
    for s in stops:
        if s.city not in brief.cities:
            errors.append(f"{s.city} is not start, end or a candidate")

    # Repeat visits: only a round trip may revisit its start city, as the last stop.
    seen: set[str] = set()
    for i, s in enumerate(stops):
        round_trip_end = i == len(stops) - 1 and i > 0 and s.city == stops[0].city
        if s.city in seen and not round_trip_end:
            errors.append(f"{s.city} is visited more than once")
        seen.add(s.city)

    # Legs and day accounting.
    resolved: list[Leg] = []
    for i, chosen in enumerate(itinerary.legs):
        leg = resolve_leg(chosen, dataset)
        if leg is None:
            errors.append(f"no {chosen.mode} leg between {chosen.a} and {chosen.b}")
            continue
        resolved.append(leg)
        expected = chosen.depart_day + leg.day_cost
        if stops[i + 1].arrive_day != expected:
            errors.append(
                f"{stops[i + 1].city}: arrives day {stops[i + 1].arrive_day}, expected {expected}"
            )
    used = sum(s.nights for s in stops) + sum(leg.day_cost for leg in resolved)
    if used != brief.days or itinerary.end_day != brief.days:
        errors.append(f"itinerary uses {used} day-slots (ends day {itinerary.end_day}), brief has {brief.days}")

    # Nights per stop and seasonal closures.
    for i, s in enumerate(stops):
        city = dataset.city(s.city)
        intermediate = 0 < i < len(stops) - 1
        if intermediate and s.nights == 0:
            errors.append(f"{s.city}: intermediate stops need at least one night")
        if s.nights > 0 and not city.min_nights <= s.nights <= city.max_nights:
            errors.append(
                f"{s.city}: {s.nights} nights outside {city.min_nights}..{city.max_nights}"
            )
        for k in range(s.nights):
            day = brief.start_date + timedelta(days=s.arrive_day + k)
            if day.month in city.closed_months:
                errors.append(f"{s.city} is closed on {day.isoformat()}")
                break

    # Member preferences.
    visited = {s.city for s in stops}
    for m in brief.members:
        for c in sorted(m.avoid & visited):
            errors.append(f"member {m.id} avoids {c}")
        for c in sorted(m.must_visit - visited):
            errors.append(f"member {m.id} must visit {c}")
        if m.max_leg_hours is not None:
            for leg in resolved:
                if leg.hours > m.max_leg_hours:
                    errors.append(
                        f"member {m.id}: {leg.a}-{leg.b} by {leg.mode} takes {leg.hours}h > {m.max_leg_hours}h"
                    )

    # Time windows: a city with windows must fit inside at least one of them.
    windows: dict[str, list[tuple[int, int]]] = {}
    for w in brief.windows:
        windows.setdefault(w.city, []).append((w.open_from, w.open_until))
    for s in stops:
        spans = windows.get(s.city)
        if spans and not any(lo <= s.arrive_day and s.arrive_day + s.nights <= hi for lo, hi in spans):
            errors.append(f"{s.city}: days {s.arrive_day}..{s.arrive_day + s.nights} outside its time windows")

    # Locks.
    nights_at: dict[str, int] = {}
    for s in stops:
        nights_at[s.city] = nights_at.get(s.city, 0) + s.nights
    for lock in brief.locks:
        if isinstance(lock, LockCity):
            if lock.include and lock.city not in visited:
                errors.append(f"lock: {lock.city} must be included")
            if not lock.include and lock.city in visited:
                errors.append(f"lock: {lock.city} must be excluded")
        elif isinstance(lock, LockNights):
            if nights_at.get(lock.city) != lock.nights:
                errors.append(f"lock: {lock.city} needs exactly {lock.nights} nights")
        elif isinstance(lock, LockLeg):
            if not any(
                {c.a, c.b} == {lock.a, lock.b} and (lock.mode is None or c.mode == lock.mode)
                for c in itinerary.legs
            ):
                mode = f" by {lock.mode}" if lock.mode else ""
                errors.append(f"lock: leg {lock.a}-{lock.b}{mode} must be used")

    # Budget.
    if len(resolved) == len(itinerary.legs):
        cost = trip_cost(itinerary, dataset)
        for m in brief.members:
            if cost > m.budget:
                errors.append(f"member {m.id}: trip costs {cost}p, budget is {m.budget}p")

    return errors
