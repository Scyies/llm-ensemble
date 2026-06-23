import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.metrics import score_ensemble, score_predictions

GOLDEN = {
    "r1": {"label": "A", "severity": "HIGH"},
    "r2": {"label": "B", "severity": "LOW"},
    "r3": {"label": "C", "severity": "LOW"},
}


def _pred(rid, label, severity):
    return {"row_id": rid, "label": label, "severity": severity, "note": "n"}


def test_perfect_score(task):
    preds = [_pred("r1", "A", "HIGH"), _pred("r2", "B", "LOW"), _pred("r3", "C", "LOW")]
    summary, rows = score_predictions(task, preds, GOLDEN)
    assert summary["exact_match"]["accuracy"] == 1.0
    assert summary["per_field"]["label"]["accuracy"] == 1.0
    assert summary["errors"] == 0
    assert len(rows) == 3


def test_partial_score_and_per_field(task):
    preds = [
        _pred("r1", "A", "HIGH"),   # fully correct
        _pred("r2", "B", "HIGH"),   # label right, severity wrong
        _pred("r3", "A", "LOW"),    # label wrong, severity right
    ]
    summary, _ = score_predictions(task, preds, GOLDEN)
    assert summary["per_field"]["label"]["correct"] == 2     # r1, r2
    assert summary["per_field"]["severity"]["correct"] == 2  # r1, r3
    assert summary["exact_match"]["correct"] == 1            # only r1


def test_missing_and_errored_predictions_count_as_wrong(task):
    preds = [_pred("r1", "A", "HIGH"), {"row_id": "r2", "error": "boom"}]
    summary, _ = score_predictions(task, preds, GOLDEN)
    assert summary["errors"] == 2          # r2 errored, r3 missing entirely
    assert summary["exact_match"]["correct"] == 1


def test_duplicate_prediction_ids_fail_fast(task):
    import pytest

    preds = [_pred("r1", "A", "HIGH"), _pred("r1", "B", "LOW")]

    with pytest.raises(ValueError, match="Duplicate prediction id 'r1'"):
        score_predictions(task, preds, GOLDEN)


def test_case_insensitive_scoring(task):
    preds = [_pred("r1", "a", "high"), _pred("r2", "b", "low"), _pred("r3", "c", "low")]
    summary, _ = score_predictions(task, preds, GOLDEN)
    assert summary["exact_match"]["accuracy"] == 1.0


def test_ensemble_coverage_and_precision(task):
    agreements = [
        {"row_id": "r1", "agreed_values": {"label": "A", "severity": "HIGH"}},
        {"row_id": "r2", "agreed_values": {"label": "B", "severity": "HIGH"}},  # severity wrong
    ]
    review = [{"row_id": "r3"}]
    summary, rows = score_ensemble(task, agreements, review, GOLDEN)
    assert summary["coverage"] == round(2 / 3, 4)
    assert summary["review_rate"] == round(1 / 3, 4)
    assert summary["agreed_accuracy"] == 0.5   # r1 right, r2 wrong
    assert len(rows) == 2


def test_ensemble_metrics_ignore_ids_outside_golden_set(task):
    agreements = [
        {"row_id": "r1", "agreed_values": {"label": "A", "severity": "HIGH"}},
        {"row_id": "not-in-golden", "agreed_values": {"label": "A", "severity": "HIGH"}},
    ]
    review = [{"row_id": "also-not-in-golden"}]

    summary, rows = score_ensemble(task, agreements, review, {"r1": GOLDEN["r1"]})

    assert summary["agreed"] == 1
    assert summary["coverage"] == 1.0
    assert summary["review_rate"] == 0.0
    assert summary["agreed_accuracy"] == 1.0
    assert rows == [
        {
            "id": "r1",
            "expected": GOLDEN["r1"],
            "agreed": {"label": "A", "severity": "HIGH"},
            "correct": True,
        }
    ]
