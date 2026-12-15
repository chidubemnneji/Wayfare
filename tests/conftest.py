from __future__ import annotations

import socket
from datetime import date

import pytest

from wayfare.data.loader import load_dataset
from wayfare.models import Brief, City, Dataset, Leg, Member

FX = {"GBP": "1", "INR": "110", "NPR": "176", "LKR": "390"}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that tries to open a network connection."""

    def guard(*args: object, **kwargs: object) -> None:
        raise RuntimeError("network access is not allowed in tests")

    monkeypatch.setattr(socket, "socket", guard)
    monkeypatch.setattr(socket, "create_connection", guard)


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    return load_dataset()


def make_city(id: str, **overrides: object) -> City:
    fields: dict[str, object] = {
        "id": id,
        "name": id.title(),
        "country": "IN",
        "lat": 20.0,
        "lon": 77.0,
        "tags": {"culture": 5},
        "min_nights": 1,
        "max_nights": 4,
        "nightly_cost": 1000,
    }
    fields.update(overrides)
    return City.model_validate(fields)


def make_member(id: str = "m1", **overrides: object) -> Member:
    fields: dict[str, object] = {
        "id": id,
        "name": id.upper(),
        "weights": {"culture": 5, "nature": 5},
        "budget": 1_000_000,
    }
    fields.update(overrides)
    return Member.model_validate(fields)


@pytest.fixture
def small_dataset() -> Dataset:
    """A five-city toy network with known numbers.

    hub --flight 1h / train 8h overnight-- bay --road 3h-- cove
    hub --flight 2h-- dune --road 2h-- cove
    dune --road 4h-- elm
    """
    cities = (
        make_city("hub", tags={"culture": 6}, nightly_cost=2000, hub=True),
        make_city("bay", tags={"nature": 9}, nightly_cost=1500),
        make_city("cove", tags={"culture": 8, "nature": 4}, nightly_cost=1000),
        make_city("dune", tags={"nature": 3}, nightly_cost=500, max_nights=3),
        make_city("elm", tags={"culture": 10}, nightly_cost=3000, closed_months=[6]),
    )
    legs = (
        Leg(a="hub", b="bay", mode="flight", hours=1.0, cost=5000),
        Leg(a="hub", b="bay", mode="train", hours=8.0, cost=1000, overnight=True),
        Leg(a="bay", b="cove", mode="road", hours=3.0, cost=800),
        Leg(a="hub", b="dune", mode="flight", hours=2.0, cost=4000),
        Leg(a="dune", b="cove", mode="road", hours=2.0, cost=600),
        Leg(a="dune", b="elm", mode="road", hours=4.0, cost=700),
    )
    return Dataset(version="toy", cities=cities, legs=legs, fx_per_gbp=FX)


def make_brief(**overrides: object) -> Brief:
    fields: dict[str, object] = {
        "id": "toy",
        "start_date": date(2027, 1, 10),
        "days": 6,
        "start_city": "hub",
        "end_city": "hub",
        "candidates": ["bay", "cove", "dune", "elm"],
        "members": [make_member("m1").model_dump(), make_member("m2", weights={"culture": 9}).model_dump()],
    }
    fields.update(overrides)
    return Brief.model_validate(fields)
