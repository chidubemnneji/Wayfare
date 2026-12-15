from __future__ import annotations

import json
from pathlib import Path

import pytest

from wayfare import __version__
from wayfare.cli import main
from wayfare.models import Brief, SolveResult


def test_dataset_validate(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["dataset", "validate"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("ok: south-asia-0.1: 30 cities")


def test_dataset_validate_rejects_bad_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"version": "x", "cities": [], "legs": [], "fx_per_gbp": {"GBP": "1"}}', encoding="utf-8")
    assert main(["--dataset", str(bad), "dataset", "validate"]) == 1
    assert "dataset invalid" in capsys.readouterr().err


def test_dataset_stats(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["dataset", "stats"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["cities_by_country"] == {"IN": 18, "LK": 7, "NP": 5}
    assert stats["cross_border_legs"] > 0
    assert stats["seasonal_closures"]["leh"] == [1, 2, 3, 4, 11, 12]


def test_brief_gen_to_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["brief", "gen", "--profile", "tiny", "--seed", "3"]) == 0
    brief = Brief.model_validate_json(capsys.readouterr().out)
    assert brief.id == "tiny-3"


def test_brief_gen_to_file_is_deterministic(tmp_path: Path) -> None:
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert main(["brief", "gen", "--profile", "lns", "--seed", "9", "--out", str(a)]) == 0
    assert main(["brief", "gen", "--profile", "lns", "--seed", "9", "--out", str(b)]) == 0
    assert a.read_text() == b.read_text()


def test_solve_baseline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    brief = tmp_path / "brief.json"
    out = tmp_path / "result.json"
    assert main(["brief", "gen", "--profile", "tiny", "--seed", "1", "--out", str(brief)]) == 0
    assert main(["solve-baseline", str(brief), "--out", str(out)]) == 0
    result = SolveResult.model_validate_json(out.read_text())
    assert result.brief_id == "tiny-1"
    assert result.status in {"feasible", "infeasible"}


def test_solve_baseline_stdout(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    brief = tmp_path / "brief.json"
    main(["brief", "gen", "--profile", "exact", "--seed", "2", "--out", str(brief)])
    assert main(["solve-baseline", str(brief)]) == 0
    assert json.loads(capsys.readouterr().out)["solver"] == "greedy-baseline"


def test_solve_baseline_rejects_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["solve-baseline", str(tmp_path / "missing.json")]) == 1
    broken = tmp_path / "broken.json"
    broken.write_text('{"id": "x"}', encoding="utf-8")
    assert main(["solve-baseline", str(broken)]) == 1
    assert "brief invalid" in capsys.readouterr().err


def test_solve_baseline_rejects_unknown_city(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    brief = {
        "id": "odd",
        "start_date": "2027-01-01",
        "days": 4,
        "start_city": "delhi",
        "end_city": "atlantis",
        "members": [{"id": "m1", "name": "A", "weights": {"food": 3}, "budget": 100000}],
    }
    path = tmp_path / "odd.json"
    path.write_text(json.dumps(brief), encoding="utf-8")
    assert main(["solve-baseline", str(path)]) == 1
    assert "atlantis" in capsys.readouterr().err


def test_usage_errors_exit_2() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["brief", "gen", "--profile", "huge", "--seed", "1"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out
