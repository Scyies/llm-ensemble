import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ensemble.json_io import parse_json_object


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


def test_sanitizes_trailing_comma_and_python_literals():
    raw = '{"category": "QUESTION", "resolved": False,}'
    assert parse_json_object(raw) == {"category": "QUESTION", "resolved": False}


def test_returns_none_for_non_json():
    assert parse_json_object("sorry, I can't help with that") is None
    assert parse_json_object("") is None
