"""Browser reports reuse the CLI's report data and keep paths out of the library view."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from llamactl.config import Config
from llamactl.web.reports import ReportError, Reports


def test_library_rows_plan_models_without_exposing_paths(isolated: SimpleNamespace, gguf_file: Path,
                                                          tmp_path: Path) -> None:
    """Rows carry fit per purpose and file names, never the model folder path."""
    from fakes import sparse_copy

    sparse_copy(gguf_file, isolated.model_dir / "alpha-Q4_K_M.gguf")
    cfg = Config(bin_dir=str(tmp_path / "bin"), model_dirs=[str(isolated.model_dir)], onboarded=True)
    rows = Reports(load=lambda: cfg).library()
    assert [(row["file"], row["quant"]) for row in rows] == [("alpha-Q4_K_M.gguf", "Q4_K_M")]
    assert rows[0]["fits"] and {"intent", "verdict", "label"} <= rows[0]["fits"][0].keys()
    assert str(isolated.model_dir) not in json.dumps(rows)


def test_usage_matches_stats_grouping(tmp_path: Path) -> None:
    """Group recorded requests like `llamactl stats`, with a daily series; refuse unknown groupings."""
    import time

    path = tmp_path / "requests.jsonl"
    now = time.time()
    rows = [{"ts": now - 60, "model": "a", "status": 200, "total_tokens": 10, "gen_tps": 20.0},
            {"ts": now - 30, "model": "a", "status": 500, "total_tokens": 0},
            {"ts": now - 10, "model": "b", "status": 200, "total_tokens": 5, "gen_tps": 40.0}]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    reports = Reports(load=lambda: Config(), requests_file=path)
    data = reports.usage("model", 7)
    assert data["available"] and data["totals"]["requests"] == 3 and data["totals"]["errors"] == 1
    assert [group["key"] for group in data["groups"]] == ["a", "b"]
    assert sum(day["requests"] for day in data["daily"]) == 3
    with pytest.raises(ReportError):
        reports.usage("secret", 7)
    assert Reports(load=lambda: Config(), requests_file=tmp_path / "none.jsonl").usage("model", 7)["available"] is False
