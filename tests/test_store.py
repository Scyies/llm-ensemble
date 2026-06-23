import json

from evaluation.store import load_leaderboard, save_run


def _record(rows):
    return {
        "kind": "single",
        "label": "same",
        "model": "demo",
        "timestamp": "2026-06-23T17:10:00",
        "metrics": {
            "n": 1,
            "exact_match": {"accuracy": 1.0},
            "per_field": {"topic": {"accuracy": 1.0}},
            "errors": 0,
        },
        "rows": rows,
    }


def test_save_run_does_not_overwrite_same_second_same_label(tmp_path):
    first = save_run(_record([{"id": "first"}]), results_dir=tmp_path)
    second = save_run(_record([{"id": "second"}]), results_dir=tmp_path)

    assert first != second
    assert len(list((tmp_path / "runs").glob("*.json"))) == 2
    assert json.loads(first.read_text(encoding="utf-8"))["rows"] == [{"id": "first"}]
    assert json.loads(second.read_text(encoding="utf-8"))["rows"] == [{"id": "second"}]
    assert len(load_leaderboard(tmp_path)) == 2
