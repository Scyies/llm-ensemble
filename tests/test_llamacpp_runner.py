import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import LlamaCppModelConfig
from runners import llamacpp_runner


class FakeLlama:
    def __init__(self, content='{"topic":"WORLD"}'):
        self.content = content
        self.calls = []

    def create_chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": self.content}}]}


def test_load_llama_uses_resolved_gguf_path(monkeypatch, tmp_path):
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"gguf")
    calls = []

    class StubLlama:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setitem(sys.modules, "llama_cpp", type("M", (), {"Llama": StubLlama}))
    config = LlamaCppModelConfig(
        name="demo",
        model_path=str(model_path),
        n_ctx=2048,
        n_gpu_layers=12,
        n_threads=4,
        chat_format="gemma",
    )

    llamacpp_runner._load_llama(config)

    assert calls == [{
        "model_path": str(model_path),
        "n_ctx": 2048,
        "n_gpu_layers": 12,
        "verbose": False,
        "n_threads": 4,
        "chat_format": "gemma",
    }]


def test_chat_completion_calls_llama_with_json_response_format():
    llm = FakeLlama()
    config = LlamaCppModelConfig(name="demo", model_path="model.gguf")

    raw = llamacpp_runner._chat_completion(
        llm,
        config,
        "Markets rallied.",
        "row-1",
        temperature=0.1,
        top_p=0.9,
    )

    assert raw == '{"topic":"WORLD"}'
    payload = llm.calls[0]
    assert payload["stream"] is False
    assert payload["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in payload["messages"]] == ["system", "user"]
    assert "Markets rallied." in payload["messages"][1]["content"]


def test_call_model_returns_error_for_missing_chat_content():
    class BadLlama:
        def create_chat_completion(self, **kwargs):
            return {"choices": [{"message": {}}]}

    config = LlamaCppModelConfig(name="demo", model_path="model.gguf")

    record = llamacpp_runner._call_model(
        BadLlama(),
        config,
        "text",
        "row-1",
        temperature=0.1,
        top_p=0.9,
    )

    assert record["error"].startswith("model call failed: ValueError:")


def test_run_writes_validated_results_from_configured_model(monkeypatch, tmp_path):
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"gguf")
    input_path = tmp_path / "input.csv"
    input_path.write_text("id,text\nrow-1,Markets rallied.\n", encoding="utf-8")

    monkeypatch.setattr(llamacpp_runner, "_load_llama", lambda config: object())

    def fake_call_model(llm, config, text, row_id, *, temperature, top_p):
        assert config.name == "qwen2.5"
        assert row_id == "row-1"
        assert text == "Markets rallied."
        return {"topic": "world"}

    monkeypatch.setattr(llamacpp_runner, "_call_model", fake_call_model)

    out = llamacpp_runner.run(
        "qwen2.5",
        input_path,
        tmp_path,
        retry=False,
        model_path=str(model_path),
    )

    assert out.name.startswith("qwen2.5-")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data == [{"topic": "WORLD", "id": "row-1", "text": "Markets rallied."}]


def test_run_retries_invalid_model_output(monkeypatch, tmp_path):
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"gguf")
    input_path = tmp_path / "input.csv"
    input_path.write_text("id,text\nrow-1,Markets rallied.\n", encoding="utf-8")
    responses = iter([{"topic": "NOT_A_TOPIC"}, {"topic": "BUSINESS"}])

    monkeypatch.setattr(llamacpp_runner, "_load_llama", lambda config: object())
    monkeypatch.setattr(
        llamacpp_runner,
        "_call_model",
        lambda *args, **kwargs: next(responses),
    )

    out = llamacpp_runner.run(
        "qwen2.5",
        input_path,
        tmp_path,
        retry=True,
        model_path=str(model_path),
    )

    data = json.loads(out.read_text(encoding="utf-8"))
    assert data[0]["topic"] == "BUSINESS"
