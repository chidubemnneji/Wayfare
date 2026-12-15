"""Deterministic seeded brief generator.

``generate_brief(seed, profile)`` always returns the same brief for the same
seed, profile and dataset. All randomness comes from a local
``random.Random(seed)``; the global ``random`` module is never used.

Profiles (``candidates`` excludes the start and end cities):

========  ==========  ========  =========
profile   candidates  days      members
========  ==========  ========  =========
tiny      3-6         3-6       2-4
exact     6-8         6-10      2-5
lns       9-12        10-14     4-6
========  ==========  ========  =========

Generated briefs are structurally valid but are *not* guaranteed to be
satisfiable; that is a solver's job to find out.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta

from wayfare.data.loader import load_dataset
from wayfare.models import (
    Brief,
    Country,
    Dataset,
    Lock,
    LockCity,
    LockNights,
    Member,
    Tag,
    TimeWindow,
)


@dataclass(frozen=True)
class Profile:
    candidates: tuple[int, int]
    days: tuple[int, int]
    members: tuple[int, int]
    countries: int


PROFILES: dict[str, Profile] = {
    "tiny": Profile(candidates=(3, 6), days=(3, 6), members=(2, 4), countries=1),
    "exact": Profile(candidates=(6, 8), days=(6, 10), members=(2, 5), countries=1),
    "lns": Profile(candidates=(9, 12), days=(10, 14), members=(4, 6), countries=2),
}

FIRST_NAMES: tuple[str, ...] = (
    "Asha", "Ben", "Chloe", "Dev", "Ella", "Farah", "Gus", "Hana",
    "Isaac", "Jaya", "Kiran", "Leo", "Maya", "Nikhil", "Olu", "Priya",
)
EPOCH = date(2027, 1, 1)
COUNTRY_WEIGHTS: tuple[tuple[Country, int], ...] = ((Country.IN, 6), (Country.NP, 2), (Country.LK, 2))


def _pick_countries(rng: random.Random, dataset: Dataset, profile: Profile, need: int) -> list[Country]:
    countries = [c for c, _ in COUNTRY_WEIGHTS]
    weights = [w for _, w in COUNTRY_WEIGHTS]
    primary = rng.choices(countries, weights=weights, k=1)[0]
    chosen = [primary]
    if profile.countries > 1 or len(dataset.cities_in(primary)) < need:
        # Nepal and Sri Lanka pair with India; India pairs with either.
        partner = rng.choice([Country.NP, Country.LK]) if primary == Country.IN else Country.IN
        chosen.append(partner)
    return chosen


def _member(
    rng: random.Random,
    index: int,
    days: int,
    must_visit: frozenset[str],
    avoid: frozenset[str],
) -> Member:
    tags = sorted(Tag, key=lambda t: t.value)
    weights = {t: rng.randint(0, 10) for t in tags}
    if not any(weights.values()):
        weights[rng.choice(tags)] = rng.randint(1, 10)
    budget = days * rng.randint(6_000, 12_000) + rng.randint(20_000, 60_000)
    return Member(
        id=f"m{index + 1}",
        name=FIRST_NAMES[index % len(FIRST_NAMES)],
        weights=weights,
        budget=budget,
        must_visit=must_visit,
        avoid=avoid,
        max_leg_hours=rng.choice([None, None, None, 12.0, 16.0]),
    )


def _connected_candidates(
    rng: random.Random, ds: Dataset, region: set[str], ends: set[str], count: int
) -> list[str]:
    """Grow the candidate set outwards along dataset legs so routes can actually join up.

    Falls back to any unused city in the region when the connected frontier runs out.
    """
    chosen: list[str] = []
    reached = set(ends)
    while len(chosen) < count:
        frontier = sorted(
            {n for c in reached for n in ds.neighbours(c) if n in region and n not in reached}
        )
        if not frontier:
            frontier = sorted(region - reached)
        if not frontier:
            break
        pick = rng.choice(frontier)
        chosen.append(pick)
        reached.add(pick)
    return sorted(chosen)


def generate_brief(seed: int, profile: str = "exact", dataset: Dataset | None = None) -> Brief:
    """Generate a structurally valid brief deterministically from ``seed``."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose from {sorted(PROFILES)}")
    spec = PROFILES[profile]
    ds = dataset if dataset is not None else load_dataset()
    rng = random.Random(seed)

    n_candidates = rng.randint(*spec.candidates)
    days = rng.randint(*spec.days)
    n_members = rng.randint(*spec.members)

    countries = _pick_countries(rng, ds, spec, n_candidates + 1)
    region = sorted((c for c in ds.cities if c.country in countries), key=lambda c: c.id)
    hubs = [c.id for c in region if c.hub and c.country == countries[0]] or [c.id for c in region]
    start = rng.choice(hubs)
    end = start if rng.random() < 0.5 else rng.choice([h for h in hubs if h != start] or [start])

    candidates = _connected_candidates(rng, ds, {c.id for c in region}, {start, end}, n_candidates)

    # Preferences: occasionally a must-visit or an avoid, never contradicting each other.
    # Must-visits and locks only use "through" cities: ones with at least two
    # neighbours inside the brief, so a route can pass through them without
    # revisiting anywhere. Dead-end cities (such as Leh, reachable only from
    # Delhi) can still be candidates, just never forced.
    brief_cities = set(candidates) | {start, end}
    through = [c for c in candidates if len(set(ds.neighbours(c)) & brief_cities) >= 2]
    must_visits = [
        frozenset({rng.choice(through)}) if through and rng.random() < 0.2 else frozenset()
        for _ in range(n_members)
    ]
    required = set().union(*must_visits)
    avoidable = [c for c in candidates if c not in required]
    avoids = [
        frozenset({rng.choice(avoidable)}) if avoidable and rng.random() < 0.25 else frozenset()
        for _ in range(n_members)
    ]
    final_members = [
        _member(rng, i, days, must_visits[i], avoids[i]) for i in range(n_members)
    ]

    windows: list[TimeWindow] = []
    if candidates and rng.random() < 0.3:
        city = rng.choice(candidates)
        open_from = rng.randint(0, max(0, days - 3))
        windows.append(TimeWindow(city=city, open_from=open_from, open_until=min(days, open_from + 3)))

    locks: list[Lock] = []
    avoided = {c for m in final_members for c in m.avoid}
    free = [c for c in through if c not in avoided and c not in {w.city for w in windows}]
    if profile != "tiny" and free and rng.random() < 0.4:
        city = rng.choice(free)
        if rng.random() < 0.5:
            locks.append(LockCity(city=city, include=True))
        else:
            ds_city = ds.city(city)
            locks.append(LockNights(city=city, nights=rng.randint(ds_city.min_nights, ds_city.max_nights)))

    return Brief(
        id=f"{profile}-{seed}",
        seed=seed,
        profile=profile,
        start_date=EPOCH + timedelta(days=rng.randint(0, 364)),
        days=days,
        start_city=start,
        end_city=end,
        candidates=tuple(candidates),
        members=tuple(final_members),
        windows=tuple(windows),
        locks=tuple(locks),
    )
