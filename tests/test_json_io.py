import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ensemble.json_io import parse_json_object, save_results


def test_parses_clean_json():
    assert parse_json_object('{"category": "BUG", "priority": "HIGH"}') == {
        "category": "BUG", "priority": "HIGH"
    }


def test_extracts_from_code_fence():
    raw = "Here you go:\n```json\n{\"category\": \"BILLING\"}\n```\nThanks!"
    assert parse_json_object(raw) == {"category": "BILLING"}


def test_extracts_largest_braced_span():
    raw = 'noise {"a": 1} more {"category": "OTHER", "priority": "LOW"} tail'
    assert parse_json_object(raw) == {"category": "OTHER", "priority": "LOW"}


def test_extracts_object_with_braces_inside_string():
    raw = 'noise {"category": "OTHER", "rationale": "literal } and { chars"} tail'
    assert parse_json_object(raw) == {
        "category": "OTHER",
        "rationale": "literal } and { chars",
    }


def test_sanitizes_trailing_comma_and_python_literals():
    raw = '{"category": "QUESTION", "resolved": False,}'
    assert parse_json_object(raw) == {"category": "QUESTION", "resolved": False}


def test_returns_none_for_non_json():
    assert parse_json_object("sorry, I can't help with that") is None
    assert parse_json_object("") is None


def test_save_results_uses_unique_timestamped_names(tmp_path):
    first = save_results([{"id": "1"}], tmp_path, "model/name")
    time.sleep(0.001)
    second = save_results([{"id": "2"}], tmp_path, "model/name")

    assert first != second
    assert first.name.startswith("model_name-")
    assert first.exists()
    assert second.exists()
