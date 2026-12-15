from __future__ import annotations

import random

import pytest

from wayfare.generator import PROFILES, generate_brief
from wayfare.models import Brief, Dataset, check_brief_against


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_same_seed_same_brief(dataset: Dataset, profile: str) -> None:
    assert generate_brief(11, profile, dataset) == generate_brief(11, profile, dataset)


def test_different_seeds_differ(dataset: Dataset) -> None:
    briefs = {generate_brief(seed, "exact", dataset).model_dump_json() for seed in range(20)}
    assert len(briefs) == 20


def test_global_random_state_is_ignored(dataset: Dataset) -> None:
    random.seed(1)
    first = generate_brief(3, "lns", dataset)
    random.seed(999)
    random.random()
    second = generate_brief(3, "lns", dataset)
    assert first == second


def test_default_dataset_is_used(dataset: Dataset) -> None:
    assert generate_brief(4) == generate_brief(4, "exact", dataset)


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_profile_ranges(dataset: Dataset, profile: str) -> None:
    spec = PROFILES[profile]
    for seed in range(60):
        brief = generate_brief(seed, profile, dataset)
        assert spec.candidates[0] <= len(brief.candidates) <= spec.candidates[1]
        assert spec.days[0] <= brief.days <= spec.days[1]
        assert spec.members[0] <= len(brief.members) <= spec.members[1]
        assert brief.profile == profile and brief.seed == seed
        assert brief.id == f"{profile}-{seed}"


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_briefs_are_valid_against_dataset(dataset: Dataset, profile: str) -> None:
    for seed in range(60):
        brief = generate_brief(seed, profile, dataset)
        assert check_brief_against(brief, dataset) == []
        assert brief.start_city not in brief.candidates
        assert brief.end_city not in brief.candidates
        assert dataset.city(brief.start_city).hub
        must = set().union(*(m.must_visit for m in brief.members))
        avoid = set().union(*(m.avoid for m in brief.members))
        assert not must & avoid


def test_lns_usually_crosses_a_border(dataset: Dataset) -> None:
    # lns briefs draw from two countries; growing along legs usually crosses the border.
    crossing = 0
    for seed in range(30):
        brief = generate_brief(seed, "lns", dataset)
        countries = {dataset.city(c).country for c in brief.cities}
        assert len(countries) <= 2
        crossing += len(countries) == 2
    assert crossing >= 15


def test_round_trip_through_json(dataset: Dataset) -> None:
    brief = generate_brief(8, "lns", dataset)
    assert Brief.model_validate_json(brief.model_dump_json()) == brief


def test_unknown_profile() -> None:
    with pytest.raises(ValueError, match="unknown profile"):
        generate_brief(1, "huge")
