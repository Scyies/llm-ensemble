import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import prompts
from config import TASK
from prompts import DEFAULT_PROMPT, PromptSpec, build_messages, resolve_prompt


def test_auto_instruction_lists_schema():
    text = DEFAULT_PROMPT.instruction
    # Every field name and every allowed value from the shipped task must appear.
    for field in TASK.fields:
        assert field.name in text
        for value in field.allowed:
            assert value in text


def test_resolve_falls_back_to_default():
    assert resolve_prompt(None) is DEFAULT_PROMPT
    assert resolve_prompt("some-unknown-model:tag") is DEFAULT_PROMPT


def test_resolve_matches_override_by_base_name(monkeypatch):
    spec = PromptSpec(system="sys", instruction="inst")
    monkeypatch.setitem(prompts.MODEL_PROMPTS, "qwen2.5", spec)
    assert resolve_prompt("qwen2.5:7b-instruct-q4_K_M") is spec
    assert resolve_prompt("qwen2.5") is spec


def test_build_messages_shape_and_content():
    msgs = build_messages("hello world", "T-1", model=None)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == DEFAULT_PROMPT.system
    assert "hello world" in msgs[1]["content"]
    assert "T-1" in msgs[1]["content"]


def test_prompt_hash_is_stable_and_sensitive():
    a = PromptSpec(system="x", instruction="y")
    b = PromptSpec(system="x", instruction="y")
    c = PromptSpec(system="x", instruction="z")
    assert a.hash() == b.hash()
    assert a.hash() != c.hash()
