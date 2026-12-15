# Wayfare

Wayfare is an offline-first group trip planner and solver framework for
multi-city trips across India, Nepal and Sri Lanka.

A **brief** describes a group: where the trip starts and ends, how many days it
lasts, which cities are on the table, and what each member likes, avoids and can
afford. A **solver** turns the brief into an **itinerary**: an ordered list of
stops with nights, joined by flights, trains or roads.

v0.1 is the foundation: immutable domain models, a curated dataset, integer
scoring, a deterministic brief generator, a command-line interface and a simple
greedy baseline solver. Exact search, large-neighbourhood search, fairness
objectives, a multi-currency ledger and a web UI are planned for later versions
and are deliberately not here yet.

## Install and test

Python 3.11 or newer.

```bash
pip install -e ".[dev]"
pytest
```

The only runtime dependency is `pydantic>=2.0`. Nothing in the package or the
tests touches the network; the test suite blocks sockets to make sure of it.

## Command line

```bash
wayfare dataset validate
wayfare dataset stats
wayfare brief gen --profile exact --seed 7 --out brief.json
wayfare solve-baseline brief.json
```

`--dataset PATH` (before the subcommand) points any command at a different
dataset file. `solve-baseline` prints a `SolveResult` as JSON, with status
`feasible` or `infeasible`.

## Layout

| Module | What it does |
| --- | --- |
| `wayfare/models.py` | Frozen Pydantic models (`City`, `Leg`, `Dataset`, `Member`, `Brief`, locks, `Itinerary`, `SolveResult`) and structural checks |
| `wayfare/scoring.py` | Integer utility functions, trip cost, and `check_itinerary`, the single source of truth for feasibility |
| `wayfare/baseline.py` | Greedy utilitarian baseline solver |
| `wayfare/generator.py` | Seeded brief generator with `tiny`, `exact` and `lns` profiles |
| `wayfare/cli.py` | `argparse` command-line interface |
| `wayfare/data/` | Bundled dataset and offline loader |

## Conventions

* **Money** is always integer pence (GBP minor units), per person. FX rates are
  stored as decimal strings for later use; v0.1 does no currency conversion.
* **Utility** is always an integer. Floats appear only in coordinates and leg
  hours.
* **Randomness** always comes from a local `random.Random(seed)`. The same seed
  and profile give the same brief on any machine.
* **Models validate structure, not feasibility.** A brief with five must-visit
  cities in two days is a valid brief; a solver will report it as infeasible.

## Day accounting

A trip has `days` day-slots, numbered `0 .. days - 1`. It starts in
`start_city` on day 0 and ends in `end_city`.

* A stop with `n` nights takes `n` day-slots.
* A leg takes one day-slot if it is overnight or longer than 6 hours
  (`Leg.day_cost == 1`); otherwise it takes none.
* A feasible itinerary uses every slot exactly once:
  `sum(stop.nights) + sum(leg.day_cost) == days`.

Further rules enforced by `check_itinerary`:

* The first stop is `start_city` (arriving on day 0); the last is `end_city`.
* The start and end stops may have 0 nights. Every stop in between needs at
  least one, and any stop with nights must stay within the city's
  `min_nights .. max_nights`.
* No city is visited twice, except that a round trip returns to its start
  city as its final stop. In the baseline that closing stop takes no nights.
* A city cannot host a night in one of its `closed_months`.
* A time window means the stay must fit inside `open_from .. open_until`:
  `open_from <= arrive_day` and `arrive_day + nights <= open_until`.
* No member's `avoid` city appears; every member's `must_visit` city does.
* No leg is longer than any member's `max_leg_hours`.
* The per-person cost (nights times nightly cost, plus leg fares) is within
  every member's budget.
* Locks: `city` locks include or exclude a city, `nights` locks fix its nights,
  and `leg` locks require that two cities are joined directly (optionally by a
  given mode).

## Scoring

```text
NIGHT_DECAY = (10, 7, 5, 3, 2, 1, 1)
city_appeal(member, city)        = sum(weight[tag] * city.tags[tag])
stop_utility(member, city, n)    = city_appeal(member, city) * sum(NIGHT_DECAY[:n])
group_utility(members, itinerary) = sum of stop_utility over every member and stop
```

Later nights in a city are worth less, so spreading the trip across cities
usually pays off, but each extra stop costs travel time and money.

## The baseline solver

`solve_baseline(brief, dataset)` builds a route by insertion: required cities
first, then locked legs, then optional cities that raise group utility. For each
route it tries a fast leg choice and a cheap one, and hands out nights one at a
time to the stop with the highest marginal utility that the tightest budget
allows. It never backtracks, so it can miss solutions; every itinerary it does
return has passed `check_itinerary`.

On the first 150 seeds of the `tiny` profile, it found a feasible itinerary for
130 of the 131 briefs that exhaustive search showed were solvable, reaching
about 92% of the best possible utility on average.

## Brief profiles

| Profile | Candidates (excluding start/end) | Days | Members |
| --- | --- | --- | --- |
| `tiny` | 3–6 | 3–6 | 2–4 |
| `exact` | 6–8 | 6–10 | 2–5 |
| `lns` | 9–12 | 10–14 | 4–6 |

Candidates are grown outwards from the start and end cities along dataset legs,
so routes can usually join up. `lns` briefs draw from two neighbouring
countries. Generated briefs are not guaranteed to be satisfiable: a fair share
are infeasible on purpose, which later exact solvers will need to prove.

## Dataset

`wayfare/data/south_asia.json` holds 30 cities (18 in India, 5 in Nepal, 7 in
Sri Lanka) and 50 curated legs (flights, trains, cross-border roads). On load,
the loader adds derived road legs between same-country cities that have no
curated road leg:

* `road_km = haversine_km * 1.4`
* 50 km/h in India, 40 km/h in Sri Lanka, 30 km/h in Nepal or to/from a
  mountain city (Leh, Darjeeling, Rishikesh, Munnar, Ella)
* hours rounded to the nearest half hour; legs over 12 hours are dropped
* cost `300 + int(6 * road_km)` pence per person

### Disclaimer

The dataset is illustrative. Coordinates are approximate; costs, travel times,
tag scores, seasonal closures and "best months" are rough, indicative figures
chosen to make planning problems realistic, not to plan a real trip. Do not rely
on them for bookings, visas, border crossings, safety or seasonal access, and
check current sources before travelling.

## License

MIT. See [LICENSE](LICENSE).
