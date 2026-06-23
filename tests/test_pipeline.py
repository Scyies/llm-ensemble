import pytest

from models import LlamaCppModelConfig
from pipeline import _preflight_cli_args, _validate_model_plan


def test_pipeline_rejects_single_model_plan_before_inference():
    with pytest.raises(ValueError, match="at least two models"):
        _validate_model_plan(["qwen2.5"], use_gemini=False)


def test_pipeline_allows_one_local_model_plus_gemini():
    _validate_model_plan(["qwen2.5"], use_gemini=True)


def test_preflight_rejects_missing_local_model_path(monkeypatch, tmp_path):
    missing = tmp_path / "missing.gguf"

    monkeypatch.setattr(
        "pipeline.resolve_local_model",
        lambda name: LlamaCppModelConfig(name=name, model_path=str(missing)),
    )

    with pytest.raises(ValueError, match="does not exist"):
        _preflight_cli_args(["demo"], use_gemini=True)
