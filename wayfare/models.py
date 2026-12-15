"""Immutable domain models for Wayfare.

All models are frozen Pydantic v2 models that forbid unknown fields. Validation
here is *structural*: formats, ranges and references between objects. Whether a
brief can actually be satisfied (for example, whether all must-visit cities fit
inside ``days``) is a question for the solvers, not for these models.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    StringConstraints,
    field_validator,
    model_validator,
)

# ---------------------------------------------------------------------------
# Enums and scalar types
# ---------------------------------------------------------------------------


class Country(StrEnum):
    IN = "IN"
    NP = "NP"
    LK = "LK"


class Currency(StrEnum):
    GBP = "GBP"
    INR = "INR"
    NPR = "NPR"
    LKR = "LKR"


class Tag(StrEnum):
    culture = "culture"
    heritage = "heritage"
    nature = "nature"
    beach = "beach"
    adventure = "adventure"
    food = "food"
    spiritual = "spiritual"
    nightlife = "nightlife"
    wildlife = "wildlife"


class Mode(StrEnum):
    flight = "flight"
    train = "train"
    road = "road"


Slug = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")]
"""Lower-case identifier such as ``delhi`` or ``sri-pada``."""

Pence = Annotated[int, Field(ge=0, strict=True)]
"""Money in integer GBP minor units. Never a float."""

Score = Annotated[int, Field(ge=0, le=10, strict=True)]
"""Integer score or weight on a 0..10 scale."""

Month = Annotated[int, Field(ge=1, le=12)]

DAY_COST_HOURS_THRESHOLD = 6.0
"""A leg longer than this many hours uses up a whole day-slot."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ---------------------------------------------------------------------------
# Dataset models
# ---------------------------------------------------------------------------


class City(_Model):
    id: Slug
    name: Annotated[str, StringConstraints(min_length=1)]
    country: Country
    lat: Annotated[float, Field(ge=-90.0, le=90.0)]
    lon: Annotated[float, Field(ge=-180.0, le=180.0)]
    tags: dict[Tag, Score]
    min_nights: Annotated[int, Field(ge=1)]
    max_nights: Annotated[int, Field(le=7)]
    nightly_cost: Pence
    closed_months: frozenset[Month] = frozenset()
    best_months: frozenset[Month] = frozenset()
    hub: bool = False

    @model_validator(mode="after")
    def _check(self) -> City:
        if self.min_nights > self.max_nights:
            raise ValueError(
                f"city {self.id}: min_nights ({self.min_nights}) > max_nights ({self.max_nights})"
            )
        overlap = self.closed_months & self.best_months
        if overlap:
            raise ValueError(
                f"city {self.id}: best_months and closed_months overlap: {sorted(overlap)}"
            )
        return self


class Leg(_Model):
    """An undirected connection between two cities. Endpoints are stored with ``a < b``."""

    a: Slug
    b: Slug
    mode: Mode
    hours: Annotated[float, Field(gt=0)]
    cost: Pence
    overnight: bool = False
    source: Literal["curated", "derived"] = "curated"

    @model_validator(mode="before")
    @classmethod
    def _normalise(cls, data: object) -> object:
        if isinstance(data, dict):
            a, b = data.get("a"), data.get("b")
            if isinstance(a, str) and isinstance(b, str) and a > b:
                data = {**data, "a": b, "b": a}
        return data

    @model_validator(mode="after")
    def _check(self) -> Leg:
        if self.a == self.b:
            raise ValueError(f"leg endpoints must differ (got {self.a!r} twice)")
        return self

    @property
    def day_cost(self) -> int:
        """Day-slots used by travelling this leg: 1 if overnight or longer than 6h, else 0."""
        return 1 if self.overnight or self.hours > DAY_COST_HOURS_THRESHOLD else 0

    def connects(self, x: str, y: str) -> bool:
        return {self.a, self.b} == {x, y}


class Dataset(_Model):
    version: Annotated[str, StringConstraints(min_length=1)]
    cities: tuple[City, ...]
    legs: tuple[Leg, ...]
    fx_per_gbp: dict[Currency, str]

    _cities_by_id: dict[str, City] = PrivateAttr(default_factory=dict)
    _legs_by_pair: dict[tuple[str, str], tuple[Leg, ...]] = PrivateAttr(default_factory=dict)
    _neighbours: dict[str, tuple[str, ...]] = PrivateAttr(default_factory=dict)

    @field_validator("fx_per_gbp")
    @classmethod
    def _check_fx(cls, value: dict[Currency, str]) -> dict[Currency, str]:
        missing = set(Currency) - set(value)
        if missing:
            raise ValueError(f"fx_per_gbp missing currencies: {sorted(missing)}")
        for currency, text in value.items():
            try:
                rate = Decimal(text)
            except InvalidOperation as exc:
                raise ValueError(f"fx rate for {currency} is not a decimal string: {text!r}") from exc
            if not rate.is_finite() or rate <= 0:
                raise ValueError(f"fx rate for {currency} must be a positive decimal: {text!r}")
        if Decimal(value[Currency.GBP]) != 1:
            raise ValueError("fx rate for GBP must be 1")
        return value

    @model_validator(mode="after")
    def _check_references(self) -> Dataset:
        ids = [c.id for c in self.cities]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate city ids: {dupes}")
        known = set(ids)
        seen: set[tuple[str, str, Mode]] = set()
        for leg in self.legs:
            for end in (leg.a, leg.b):
                if end not in known:
                    raise ValueError(f"leg {leg.a}-{leg.b} references unknown city {end!r}")
            key = (leg.a, leg.b, leg.mode)
            if key in seen:
                raise ValueError(f"duplicate leg {leg.a}-{leg.b} by {leg.mode}")
            seen.add(key)
        return self

    def model_post_init(self, __context: object) -> None:
        self._cities_by_id = {c.id: c for c in self.cities}
        by_pair: dict[tuple[str, str], list[Leg]] = {}
        nbrs: dict[str, set[str]] = {c.id: set() for c in self.cities}
        # Runs before the reference check above has rejected bad legs, so be tolerant here.
        for leg in self.legs:
            by_pair.setdefault((leg.a, leg.b), []).append(leg)
            nbrs.setdefault(leg.a, set()).add(leg.b)
            nbrs.setdefault(leg.b, set()).add(leg.a)
        self._legs_by_pair = {k: tuple(v) for k, v in by_pair.items()}
        self._neighbours = {k: tuple(sorted(v)) for k, v in nbrs.items()}

    def city(self, id: str) -> City:
        try:
            return self._cities_by_id[id]
        except KeyError:
            raise KeyError(f"unknown city {id!r}") from None

    def has_city(self, id: str) -> bool:
        return id in self._cities_by_id

    def legs_between(self, a: str, b: str) -> tuple[Leg, ...]:
        key = (a, b) if a < b else (b, a)
        return self._legs_by_pair.get(key, ())

    def neighbours(self, id: str) -> tuple[str, ...]:
        self.city(id)
        return self._neighbours[id]

    def cities_in(self, country: Country) -> tuple[City, ...]:
        return tuple(c for c in self.cities if c.country == country)


# ---------------------------------------------------------------------------
# Brief models
# ---------------------------------------------------------------------------


class Member(_Model):
    id: Slug
    name: Annotated[str, StringConstraints(min_length=1)]
    weights: dict[Tag, Score]
    budget: Pence
    must_visit: frozenset[Slug] = frozenset()
    avoid: frozenset[Slug] = frozenset()
    max_leg_hours: Annotated[float, Field(gt=0)] | None = None

    @model_validator(mode="after")
    def _check(self) -> Member:
        if not any(w > 0 for w in self.weights.values()):
            raise ValueError(f"member {self.id}: at least one tag weight must be > 0")
        overlap = self.must_visit & self.avoid
        if overlap:
            raise ValueError(f"member {self.id}: must_visit and avoid overlap: {sorted(overlap)}")
        return self


class TimeWindow(_Model):
    """A city may only be occupied on day-slots ``open_from .. open_until - 1``."""

    city: Slug
    open_from: Annotated[int, Field(ge=0)]
    open_until: int

    @model_validator(mode="after")
    def _check(self) -> TimeWindow:
        if self.open_until <= self.open_from:
            raise ValueError(
                f"window for {self.city}: open_until ({self.open_until}) must be > open_from ({self.open_from})"
            )
        return self


class LockCity(_Model):
    kind: Literal["city"] = "city"
    city: Slug
    include: bool


class LockNights(_Model):
    kind: Literal["nights"] = "nights"
    city: Slug
    nights: Annotated[int, Field(ge=1)]


class LockLeg(_Model):
    kind: Literal["leg"] = "leg"
    a: Slug
    b: Slug
    mode: Mode | None = None

    @model_validator(mode="after")
    def _check(self) -> LockLeg:
        if self.a == self.b:
            raise ValueError("leg lock endpoints must differ")
        return self


Lock = Annotated[LockCity | LockNights | LockLeg, Field(discriminator="kind")]


class Brief(_Model):
    id: Annotated[str, StringConstraints(min_length=1)]
    seed: int | None = None
    profile: str | None = None
    start_date: date
    days: Annotated[int, Field(ge=2, le=21)]
    start_city: Slug
    end_city: Slug
    candidates: tuple[Slug, ...] = ()
    members: tuple[Member, ...]
    windows: tuple[TimeWindow, ...] = ()
    locks: tuple[Lock, ...] = ()

    @property
    def cities(self) -> frozenset[str]:
        """Every city this brief may route through: start, end and candidates."""
        return frozenset({self.start_city, self.end_city, *self.candidates})

    @model_validator(mode="after")
    def _check(self) -> Brief:
        if len(set(self.candidates)) != len(self.candidates):
            raise ValueError("candidates contain duplicates")
        if not self.members:
            raise ValueError("a brief needs at least one member")
        member_ids = [m.id for m in self.members]
        if len(set(member_ids)) != len(member_ids):
            raise ValueError("member ids must be unique")

        allowed = self.cities

        def need(city: str, where: str) -> None:
            if city not in allowed:
                raise ValueError(f"{where} references {city!r}, which is not start, end or a candidate")

        for m in self.members:
            for c in sorted(m.must_visit):
                need(c, f"member {m.id} must_visit")
            for c in sorted(m.avoid):
                need(c, f"member {m.id} avoid")
        for w in self.windows:
            need(w.city, "time window")
            if w.open_until > self.days:
                raise ValueError(
                    f"window for {w.city}: open_until ({w.open_until}) exceeds days ({self.days})"
                )
        for lock in self.locks:
            if isinstance(lock, LockLeg):
                need(lock.a, "leg lock")
                need(lock.b, "leg lock")
            else:
                need(lock.city, f"{lock.kind} lock")
                if isinstance(lock, LockNights) and lock.nights > self.days:
                    raise ValueError(f"nights lock for {lock.city} exceeds days ({self.days})")
        return self


def check_brief_against(brief: Brief, dataset: Dataset) -> list[str]:
    """Return structural problems between a brief and a dataset (empty list means OK).

    This only checks references: cities exist and locked legs exist. It does not
    decide whether the brief is satisfiable.
    """
    errors: list[str] = []
    for city in sorted(brief.cities):
        if not dataset.has_city(city):
            errors.append(f"unknown city {city!r}")
    for lock in brief.locks:
        if not isinstance(lock, LockLeg):
            continue
        if not (dataset.has_city(lock.a) and dataset.has_city(lock.b)):
            continue
        legs = dataset.legs_between(lock.a, lock.b)
        if lock.mode is not None:
            legs = tuple(leg for leg in legs if leg.mode == lock.mode)
        if not legs:
            mode = f" by {lock.mode}" if lock.mode else ""
            errors.append(f"leg lock {lock.a}-{lock.b}{mode}: no such leg in dataset")
    return errors


# ---------------------------------------------------------------------------
# Solutions
# ---------------------------------------------------------------------------


class Stop(_Model):
    city: Slug
    arrive_day: Annotated[int, Field(ge=0)]
    nights: Annotated[int, Field(ge=0)]


class ChosenLeg(_Model):
    """A leg as travelled: from ``a`` to ``b`` (direction matters here), departing on ``depart_day``."""

    a: Slug
    b: Slug
    mode: Mode
    depart_day: Annotated[int, Field(ge=0)]


class Itinerary(_Model):
    stops: tuple[Stop, ...]
    legs: tuple[ChosenLeg, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> Itinerary:
        if not self.stops:
            raise ValueError("an itinerary needs at least one stop")
        if len(self.legs) != len(self.stops) - 1:
            raise ValueError(
                f"expected {len(self.stops) - 1} legs for {len(self.stops)} stops, got {len(self.legs)}"
            )
        if self.stops[0].arrive_day != 0:
            raise ValueError("the first stop must start on day 0")
        for i, leg in enumerate(self.legs):
            here, there = self.stops[i], self.stops[i + 1]
            if (leg.a, leg.b) != (here.city, there.city):
                raise ValueError(
                    f"leg {i} goes {leg.a}->{leg.b} but stops are {here.city}->{there.city}"
                )
            if leg.depart_day != here.arrive_day + here.nights:
                raise ValueError(f"leg {i} departs on day {leg.depart_day}, expected {here.arrive_day + here.nights}")
            if there.arrive_day not in (leg.depart_day, leg.depart_day + 1):
                raise ValueError(f"stop {i + 1} arrives on day {there.arrive_day}, inconsistent with leg {i}")
        return self

    @property
    def end_day(self) -> int:
        last = self.stops[-1]
        return last.arrive_day + last.nights


class SolveResult(_Model):
    brief_id: str
    status: Literal["optimal", "feasible", "infeasible"]
    itinerary: Itinerary | None = None
    objective: int | None = None
    elapsed_ms: Annotated[int, Field(ge=0)]
    solver: str
    diagnostics: dict[str, str | int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> SolveResult:
        if self.status == "infeasible":
            if self.itinerary is not None:
                raise ValueError("an infeasible result carries no itinerary")
        elif self.itinerary is None or self.objective is None:
            raise ValueError(f"a {self.status} result needs an itinerary and an objective")
        return self
