import pytest

from models import LlamaCppModelConfig
from pipeline import _preflight_cli_args, _validate_model_plan


def test_pipeline_rejects_single_model_plan_before_inference():
    with pytest.raises(ValueError, match="at least two models"):
        _validate_model_plan(["qwen2.5"], use_gemini=False)


def test_pipeline_allows_one_local_model_plus_gemini():
    _validate_model_plan(["qwen2.5"], use_gemini=True)


def test_pipeline_rejects_duplicate_local_models():
    with pytest.raises(ValueError, match="only appear once"):
        _validate_model_plan(["qwen2.5", "qwen2.5"], use_gemini=False)


def test_preflight_rejects_missing_local_model_path(monkeypatch, tmp_path):
    missing = tmp_path / "missing.gguf"

    monkeypatch.setattr(
        "pipeline.resolve_local_model",
        lambda name: LlamaCppModelConfig(name=name, model_path=str(missing)),
    )
    monkeypatch.setattr("pipeline.resolve_api_key", lambda explicit: "key")

    with pytest.raises(ValueError, match="does not exist"):
        _preflight_cli_args(["demo"], use_gemini=True)


def test_preflight_rejects_use_gemini_without_api_key(monkeypatch, tmp_path):
    present = tmp_path / "model.gguf"
    present.write_bytes(b"")

    monkeypatch.setattr(
        "pipeline.resolve_local_model",
        lambda name: LlamaCppModelConfig(name=name, model_path=str(present)),
    )
    monkeypatch.setattr("pipeline.resolve_api_key", lambda explicit: None)

    with pytest.raises(ValueError, match="no API key"):
        _preflight_cli_args(["demo"], use_gemini=True)


def test_preflight_rejects_colliding_output_basenames(monkeypatch, tmp_path):
    present = tmp_path / "model.gguf"
    present.write_bytes(b"")

    # Two distinct model names that resolve to the same result_basename.
    monkeypatch.setattr(
        "pipeline.resolve_local_model",
        lambda name: LlamaCppModelConfig(name=name, model_path=str(present), output_name="shared"),
    )
    monkeypatch.setattr("pipeline.resolve_api_key", lambda explicit: "key")

    with pytest.raises(ValueError, match="collides"):
        _preflight_cli_args(["a", "b"], use_gemini=False)
