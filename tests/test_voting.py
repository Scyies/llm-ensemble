import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ensemble.json_io import save_json
from ensemble.voting import compare
from tests.helpers import make_row


def _write(tmp_path: Path, name: str, rows: list[dict]) -> Path:
    return save_json(rows, tmp_path / f"{name}-1-1.json")


def test_unanimous_is_agreement(tmp_path, task):
    a = _write(tmp_path, "m1", [make_row("r1", "A", "HIGH")])
    b = _write(tmp_path, "m2", [make_row("r1", "A", "HIGH")])
    agreements, review = compare(task, [a, b], majority_when_odd=True)
    assert len(agreements) == 1 and not review
    assert agreements[0]["agreed_values"] == {"label": "A", "severity": "HIGH"}
    assert agreements[0]["agreement_basis"] == "unanimous"


def test_disagreement_goes_to_review(tmp_path, task):
    a = _write(tmp_path, "m1", [make_row("r1", "A", "HIGH")])
    b = _write(tmp_path, "m2", [make_row("r1", "B", "HIGH")])
    agreements, review = compare(task, [a, b], majority_when_odd=True)
    assert not agreements and len(review) == 1
    assert "label" in review[0]["differences"]
    assert "severity" not in review[0]["differences"]  # severity agreed


def test_majority_when_odd_resolves(tmp_path, task):
    a = _write(tmp_path, "m1", [make_row("r1", "A", "HIGH")])
    b = _write(tmp_path, "m2", [make_row("r1", "A", "HIGH")])
    c = _write(tmp_path, "m3", [make_row("r1", "B", "HIGH")])
    agreements, review = compare(task, [a, b, c], majority_when_odd=True)
    assert len(agreements) == 1 and not review
    assert agreements[0]["agreed_values"]["label"] == "A"
    assert agreements[0]["agreement_basis"] == "majority"


def test_no_majority_when_disabled(tmp_path, task):
    a = _write(tmp_path, "m1", [make_row("r1", "A", "HIGH")])
    b = _write(tmp_path, "m2", [make_row("r1", "A", "HIGH")])
    c = _write(tmp_path, "m3", [make_row("r1", "B", "HIGH")])
    agreements, review = compare(task, [a, b, c], majority_when_odd=False)
    assert not agreements and len(review) == 1


def test_model_error_forces_review(tmp_path, task):
    a = _write(tmp_path, "m1", [make_row("r1", "A", "HIGH")])
    b = _write(tmp_path, "m2", [{"row_id": "r1", "error": "boom"}])
    agreements, review = compare(task, [a, b], majority_when_odd=True)
    assert not agreements and len(review) == 1
    assert review[0]["any_error"] is True
    assert review[0]["errors_by_model"] == {"m2-1-1": "boom"}


def test_duplicate_model_output_ids_fail_fast(tmp_path, task):
    a = _write(tmp_path, "m1", [make_row("r1", "A", "HIGH"), make_row("r1", "B", "LOW")])
    b = _write(tmp_path, "m2", [make_row("r1", "A", "HIGH")])

    import pytest

    with pytest.raises(ValueError, match="Duplicate row id 'r1'"):
        compare(task, [a, b], majority_when_odd=True)


def test_duplicate_model_output_stems_fail_fast(tmp_path, task):
    a_dir = tmp_path / "a"
    b_dir = tmp_path / "b"
    a_dir.mkdir()
    b_dir.mkdir()
    a = save_json([make_row("r1", "A", "HIGH")], a_dir / "same.json")
    b = save_json([make_row("r1", "B", "LOW")], b_dir / "same.json")

    import pytest

    with pytest.raises(ValueError, match="unique"):
        compare(task, [a, b], majority_when_odd=True)


def test_case_insensitive_normalization(tmp_path, task):
    a = _write(tmp_path, "m1", [make_row("r1", "a", "high")])
    b = _write(tmp_path, "m2", [make_row("r1", "A", "HIGH")])
    agreements, review = compare(task, [a, b], majority_when_odd=True)
    assert len(agreements) == 1 and not review
    assert agreements[0]["agreed_values"]["label"] == "A"
