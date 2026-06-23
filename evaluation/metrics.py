"""Score predictions against a golden set.

All comparisons go through ``normalize_field`` so casing/accents and allowed-value
aliasing are handled the same way the voting stage handles them.
"""

from __future__ import annotations

from typing import Any

from config import TaskConfig
from ensemble.tabular_io import cell_to_str
from ensemble.validation import normalize_field


def _correct(task: TaskConfig, field: str, expected: Any, predicted: Any) -> bool:
    exp = normalize_field(task, field, expected)
    got = normalize_field(task, field, predicted)
    return exp != "" and exp == got


def score_predictions(
    task: TaskConfig,
    predictions: list[dict[str, Any]],
    golden: dict[str, dict[str, str]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score one model's predictions. Returns (summary_metrics, per_row_detail)."""
    id_key = task.columns.id
    fields = [f.name for f in task.vote_fields]
    by_id = _index_predictions(predictions, id_key)

    per_field = {f: {"correct": 0, "total": 0} for f in fields}
    exact_correct = 0
    errors = 0
    rows: list[dict[str, Any]] = []

    for rid, expected in golden.items():
        pred = by_id.get(rid)
        has_error = pred is None or (isinstance(pred, dict) and "error" in pred)
        if has_error:
            errors += 1
        correctness = {}
        all_ok = True
        for field in fields:
            ok = (not has_error) and _correct(task, field, expected.get(field), (pred or {}).get(field))
            correctness[field] = ok
            per_field[field]["total"] += 1
            per_field[field]["correct"] += int(ok)
            all_ok = all_ok and ok
        exact_correct += int(all_ok)
        rows.append({
            "id": rid,
            "expected": expected,
            "predicted": {f: (pred or {}).get(f, "") for f in fields},
            "correct": correctness,
            "error": bool(has_error),
        })

    n = len(golden)
    summary = {
        "n": n,
        "errors": errors,
        "per_field": {
            f: {**c, "accuracy": _ratio(c["correct"], c["total"])}
            for f, c in per_field.items()
        },
        "exact_match": {"correct": exact_correct, "total": n, "accuracy": _ratio(exact_correct, n)},
    }
    return summary, rows


def _index_predictions(predictions: list[dict[str, Any]], id_key: str) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    positions: dict[str, int] = {}
    duplicates: list[tuple[str, int, int]] = []

    for pos, pred in enumerate(predictions, start=1):
        if not isinstance(pred, dict):
            continue
        rid = cell_to_str(pred.get(id_key, ""))
        if not rid:
            continue
        if rid in by_id:
            duplicates.append((rid, positions[rid], pos))
        else:
            by_id[rid] = pred
            positions[rid] = pos

    if duplicates:
        details = "; ".join(
            f"Duplicate prediction id {rid!r} at records {first} and {again}"
            for rid, first, again in duplicates[:10]
        )
        raise ValueError(f"Invalid predictions: {details}")

    return by_id


def score_ensemble(
    task: TaskConfig,
    agreements: list[dict[str, Any]],
    review_queue: list[dict[str, Any]],
    golden: dict[str, dict[str, str]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score the ensemble: coverage (auto-accept rate) and precision on agreed rows.

    This is the metric that matters for a precision-first pipeline: how often do
    the models agree (coverage), and when they do, how often are they right
    (agreed_accuracy)?
    """
    id_key = task.columns.id
    fields = [f.name for f in task.vote_fields]
    n = len(golden)
    golden_ids = set(golden)
    agreements_by_id = {
        cell_to_str(rec.get(id_key, "")): rec
        for rec in agreements
        if isinstance(rec, dict) and cell_to_str(rec.get(id_key, "")) in golden_ids
    }

    agreed_correct = 0
    rows: list[dict[str, Any]] = []
    for rid, expected in golden.items():
        rec = agreements_by_id.get(rid)
        if rec is None:
            continue
        agreed = rec.get("agreed_values", {})
        ok = all(_correct(task, f, expected.get(f), agreed.get(f)) for f in fields)
        agreed_correct += int(ok)
        rows.append({"id": rid, "expected": expected, "agreed": agreed, "correct": ok})

    n_agreed = len(agreements_by_id)
    n_review = n - n_agreed
    summary = {
        "n": n,
        "agreed": n_agreed,
        "review": n_review,
        "coverage": _ratio(n_agreed, n),
        "review_rate": _ratio(n_review, n),
        "agreed_accuracy": _ratio(agreed_correct, n_agreed),
    }
    return summary, rows


def _ratio(num: int, den: int) -> float:
    return round(num / den, 4) if den else 0.0
