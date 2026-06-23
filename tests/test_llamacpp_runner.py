import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import LlamaCppModelConfig
from runners import llamacpp_runner


def test_chat_completion_posts_openai_compatible_payload(monkeypatch):
    calls = []

    def fake_request_json(method, url, *, payload=None, timeout_s=120):
        calls.append((method, url, payload, timeout_s))
        return {"choices": [{"message": {"content": '{"topic":"WORLD"}'}}]}

    monkeypatch.setattr(llamacpp_runner, "_request_json", fake_request_json)
    config = LlamaCppModelConfig(
        name="demo",
        model="demo.gguf",
        base_url="http://example.test:8081/v1",
        timeout_s=7,
    )

    raw = llamacpp_runner._chat_completion(
        config,
        "Markets rallied.",
        "row-1",
        temperature=0.1,
        top_p=0.9,
    )

    assert raw == '{"topic":"WORLD"}'
    method, url, payload, timeout_s = calls[0]
    assert method == "POST"
    assert url == "http://example.test:8081/v1/chat/completions"
    assert timeout_s == 7
    assert payload["model"] == "demo.gguf"
    assert payload["stream"] is False
    assert payload["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in payload["messages"]] == ["system", "user"]
    assert "Markets rallied." in payload["messages"][1]["content"]


def test_call_model_returns_error_for_missing_chat_content(monkeypatch):
    monkeypatch.setattr(
        llamacpp_runner,
        "_request_json",
        lambda *args, **kwargs: {"choices": [{"message": {}}]},
    )
    config = LlamaCppModelConfig(name="demo", base_url="http://example.test:8081")

    record = llamacpp_runner._call_model(
        config,
        "text",
        "row-1",
        temperature=0.1,
        top_p=0.9,
    )

    assert record["error"].startswith("model call failed: ValueError:")


def test_run_writes_validated_results_from_configured_model(monkeypatch, tmp_path):
    input_path = tmp_path / "input.csv"
    input_path.write_text("id,text\nrow-1,Markets rallied.\n", encoding="utf-8")

    monkeypatch.setattr(llamacpp_runner, "check_llamacpp", lambda config: None)

    def fake_call_model(config, text, row_id, *, temperature, top_p):
        assert config.name == "qwen2.5"
        assert row_id == "row-1"
        assert text == "Markets rallied."
        return {"topic": "world"}

    monkeypatch.setattr(llamacpp_runner, "_call_model", fake_call_model)

    out = llamacpp_runner.run("qwen2.5", input_path, tmp_path, retry=False)

    assert out.name.startswith("qwen2.5-")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data == [{"topic": "WORLD", "id": "row-1", "text": "Markets rallied."}]


def test_run_retries_invalid_model_output(monkeypatch, tmp_path):
    input_path = tmp_path / "input.csv"
    input_path.write_text("id,text\nrow-1,Markets rallied.\n", encoding="utf-8")
    responses = iter([{"topic": "NOT_A_TOPIC"}, {"topic": "BUSINESS"}])

    monkeypatch.setattr(llamacpp_runner, "check_llamacpp", lambda config: None)
    monkeypatch.setattr(
        llamacpp_runner,
        "_call_model",
        lambda *args, **kwargs: next(responses),
    )

    out = llamacpp_runner.run("qwen2.5", input_path, tmp_path, retry=True)

    data = json.loads(out.read_text(encoding="utf-8"))
    assert data[0]["topic"] == "BUSINESS"
