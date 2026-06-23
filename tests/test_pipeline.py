import pytest

from pipeline import _validate_model_plan


def test_pipeline_rejects_single_model_plan_before_inference():
    with pytest.raises(ValueError, match="at least two models"):
        _validate_model_plan(["qwen2.5"], use_gemini=False)


def test_pipeline_allows_one_local_model_plus_gemini():
    _validate_model_plan(["qwen2.5"], use_gemini=True)
