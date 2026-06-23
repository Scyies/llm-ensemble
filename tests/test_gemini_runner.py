import json

from runners import gemini_runner


class FakeGeminiRunner:
    def __init__(self, model, api_key):
        self.responses = iter([{"topic": "NOT_A_TOPIC"}, {"topic": "BUSINESS"}])

    def classify(self, text, row_id):
        return next(self.responses)


def test_run_retries_schema_invalid_model_output(monkeypatch, tmp_path):
    input_path = tmp_path / "input.csv"
    input_path.write_text("id,text\nrow-1,Markets rallied.\n", encoding="utf-8")
    monkeypatch.setattr(gemini_runner, "GeminiRunner", FakeGeminiRunner)

    out = gemini_runner.run("gemini-test", input_path, tmp_path, api_key="key")

    data = json.loads(out.read_text(encoding="utf-8"))
    assert data[0]["topic"] == "BUSINESS"
