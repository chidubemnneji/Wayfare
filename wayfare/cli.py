"""Command-line interface.

    wayfare dataset validate
    wayfare dataset stats
    wayfare brief gen --profile exact --seed 7 [--out brief.json]
    wayfare solve-baseline brief.json [--out result.json]

Exit codes: 0 on success (including an ``infeasible`` solve result), 1 for
invalid input, 2 for usage errors.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from wayfare import __version__
from wayfare.baseline import solve_baseline
from wayfare.data.loader import load_dataset
from wayfare.generator import PROFILES, generate_brief
from wayfare.models import Brief, check_brief_against


def _write(text: str, out: str | None) -> None:
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def _cmd_dataset_validate(args: argparse.Namespace) -> int:
    try:
        ds = load_dataset(args.dataset)
    except (ValidationError, ValueError, OSError) as exc:
        print(f"dataset invalid: {exc}", file=sys.stderr)
        return 1
    sources = Counter(leg.source for leg in ds.legs)
    print(
        f"ok: {ds.version}: {len(ds.cities)} cities, {len(ds.legs)} legs "
        f"({sources['curated']} curated, {sources['derived']} derived)"
    )
    return 0


def _cmd_dataset_stats(args: argparse.Namespace) -> int:
    try:
        ds = load_dataset(args.dataset)
    except (ValidationError, ValueError, OSError) as exc:
        print(f"dataset invalid: {exc}", file=sys.stderr)
        return 1
    stats = {
        "version": ds.version,
        "cities": len(ds.cities),
        "cities_by_country": dict(sorted(Counter(c.country.value for c in ds.cities).items())),
        "hubs": sorted(c.id for c in ds.cities if c.hub),
        "legs": len(ds.legs),
        "legs_by_mode": dict(sorted(Counter(leg.mode.value for leg in ds.legs).items())),
        "legs_by_source": dict(sorted(Counter(leg.source for leg in ds.legs).items())),
        "cross_border_legs": sum(
            1 for leg in ds.legs if ds.city(leg.a).country != ds.city(leg.b).country
        ),
        "seasonal_closures": {
            c.id: sorted(c.closed_months) for c in ds.cities if c.closed_months
        },
    }
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_brief_gen(args: argparse.Namespace) -> int:
    brief = generate_brief(args.seed, args.profile, load_dataset(args.dataset))
    _write(brief.model_dump_json(indent=2), args.out)
    return 0


def _cmd_solve_baseline(args: argparse.Namespace) -> int:
    try:
        brief = Brief.model_validate_json(Path(args.brief_file).read_text(encoding="utf-8"))
    except OSError as exc:
        print(f"cannot read brief: {exc}", file=sys.stderr)
        return 1
    except ValidationError as exc:
        print(f"brief invalid: {exc}", file=sys.stderr)
        return 1
    ds = load_dataset(args.dataset)
    problems = check_brief_against(brief, ds)
    if problems:
        for p in problems:
            print(f"brief invalid: {p}", file=sys.stderr)
        return 1
    result = solve_baseline(brief, ds)
    _write(result.model_dump_json(indent=2), args.out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wayfare", description="Offline group trip planner.")
    parser.add_argument("--version", action="version", version=f"wayfare {__version__}")
    parser.add_argument(
        "--dataset", default=None, help="path to a dataset JSON file (default: bundled South Asia)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    dataset = sub.add_parser("dataset", help="inspect the dataset")
    dsub = dataset.add_subparsers(dest="dataset_command", required=True)
    dsub.add_parser("validate", help="load and validate the dataset").set_defaults(func=_cmd_dataset_validate)
    dsub.add_parser("stats", help="print dataset statistics as JSON").set_defaults(func=_cmd_dataset_stats)

    brief = sub.add_parser("brief", help="work with briefs")
    bsub = brief.add_subparsers(dest="brief_command", required=True)
    gen = bsub.add_parser("gen", help="generate a deterministic brief")
    gen.add_argument("--profile", choices=sorted(PROFILES), default="exact")
    gen.add_argument("--seed", type=int, required=True)
    gen.add_argument("--out", default=None, help="write to FILE instead of stdout")
    gen.set_defaults(func=_cmd_brief_gen)

    solve = sub.add_parser("solve-baseline", help="solve a brief with the greedy baseline")
    solve.add_argument("brief_file")
    solve.add_argument("--out", default=None, help="write to FILE instead of stdout")
    solve.set_defaults(func=_cmd_solve_baseline)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
