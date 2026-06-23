"""End-to-end ensemble pipeline, orchestrated with Prefect.

Steps:
  1. (optional) verify a CUDA GPU is present for the local models
  2. run each local llama.cpp-served model over the input table
  3. (optional) run a hosted Gemini model
  4. vote field-by-field, splitting rows into agreements and a review queue
  5. export the agreed rows to CSV

Run locally without any Prefect server:  ``python pipeline.py --input examples/sample_news.csv``
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Callable, cast
from uuid import UUID

from prefect import flow, get_run_logger, task
from prefect.artifacts import (
    create_markdown_artifact,
    create_progress_artifact,
    update_progress_artifact,
)
from prefect.runtime import flow_run as runtime_flow_run

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import TASK  # noqa: E402
from ensemble.json_io import save_json  # noqa: E402
from ensemble.voting import compare  # noqa: E402
from models import DEFAULT_LOCAL_MODEL_NAMES, resolve_local_model, resolve_model_path  # noqa: E402
from runners.gemini_runner import resolve_api_key  # noqa: E402

MODEL_OUTPUTS_DIR = ROOT / "model_outputs"
RESULTS_DIR = ROOT / "results"

# Local llama.cpp model config names from models.py. Override with --models.
DEFAULT_LOCAL_MODELS = DEFAULT_LOCAL_MODEL_NAMES

_PROGRESS_RE = re.compile(r"(?i)\bprogress:\s*(\d+)\s*/\s*(\d+)\s*\(([\d.]+)%\)")


def _validate_model_plan(local_models: list[str], *, use_gemini: bool) -> None:
    count = len(local_models) + int(use_gemini)
    if count < 2:
        raise ValueError(
            "Ensemble comparison requires at least two models. "
            "Provide at least two --models, or one local model plus --use-gemini."
        )
    duplicates = [name for name, n in Counter(local_models).items() if n > 1]
    if duplicates:
        raise ValueError(
            "Each local model can only appear once; voting needs distinct members. "
            f"Duplicate --models: {', '.join(map(repr, duplicates))}"
        )


def _preflight_cli_args(local_models: list[str], *, use_gemini: bool) -> None:
    """Validate cheap CLI mistakes before Prefect starts a flow/server."""
    _validate_model_plan(local_models, use_gemini=use_gemini)
    errors: list[str] = []
    basenames: dict[str, str] = {}
    for model in local_models:
        try:
            config = resolve_local_model(model)
            path = resolve_model_path(config)
        except Exception as exc:
            errors.append(f"{model}: {exc}")
            continue
        if config.result_basename in basenames:
            errors.append(
                f"{model}: output basename {config.result_basename!r} collides with "
                f"{basenames[config.result_basename]!r}; set distinct output_name in models.py"
            )
        else:
            basenames[config.result_basename] = model
        if not path.exists():
            errors.append(f"{model}: GGUF model file does not exist: {path}")
        elif not path.is_file():
            errors.append(f"{model}: GGUF model path is not a file: {path}")
    if use_gemini and not resolve_api_key(None):
        errors.append(
            "use-gemini requested but no API key found. Set GEMINI_API_KEY or "
            "GOOGLE_API_KEY (env or .env), or drop --use-gemini."
        )
    if errors:
        raise ValueError("Invalid model plan:\n- " + "\n- ".join(errors))


def _run_subprocess(cmd: list[str], on_line: Callable[[str], None], logger) -> None:
    proc = subprocess.Popen(cmd, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, bufsize=1, env=os.environ.copy())
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip("\r\n")
        if line:
            logger.info(line)
            on_line(line)
    if proc.wait() != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")


def _parse_progress(line: str) -> float | None:
    m = _PROGRESS_RE.search(line)
    return float(m.group(3)) if m else None


def check_gpu(min_vram_gb: int = 6, *, warn=None) -> None:
    """Vendor-aware GPU pre-check (NVIDIA / AMD ROCm / Vulkan).

    - NVIDIA: query total VRAM via ``nvidia-smi`` and enforce ``min_vram_gb``.
    - AMD / Vulkan: accept if ``rocm-smi``, ``amd-smi`` or ``vulkaninfo`` is
      present and healthy.
    - Otherwise: warn and continue — the configured llama.cpp server may still
      be remote or already running with GPU acceleration.
      Raises only on a *confirmed* shortfall (an NVIDIA GPU below the VRAM floor).

    Use ``--no-require-gpu`` to skip this guard entirely.
    """
    warn = warn or (lambda msg: print(f"[warn] {msg}", file=sys.stderr))

    # NVIDIA: real VRAM check when the tool exists.
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True, capture_output=True,
        )
        if proc.returncode == 0:
            mems = [int(x) for x in proc.stdout.split() if x.strip().isdigit()]
            if mems and max(mems) >= min_vram_gb * 1024:
                return
            if mems:  # a GPU was reported, and it is genuinely below the floor
                raise RuntimeError(
                    f"NVIDIA GPU found but needs >= {min_vram_gb} GB VRAM "
                    f"(found {max(mems)} MiB). Use --no-require-gpu to override."
                )
            # nvidia-smi ran but reported no parseable VRAM — fall through to warn.
    except FileNotFoundError:
        pass  # no NVIDIA driver — fall through to AMD / generic handling

    # AMD / Vulkan: presence of a working tool is enough (output formats vary).
    # vulkaninfo returning 0 means a Vulkan-capable device is visible.
    for tool in (["rocm-smi"], ["amd-smi"], ["vulkaninfo", "--summary"], ["vulkaninfo"]):
        try:
            if subprocess.run(tool, text=True, capture_output=True).returncode == 0:
                return
        except FileNotFoundError:
            continue

    # No vendor tool to inspect. Don't block: the configured llama.cpp server may
    # be remote or already running with GPU acceleration.
    warn("No GPU tool found (nvidia-smi / rocm-smi / amd-smi / vulkaninfo). "
         "Skipping the local VRAM check. "
         "Pass --no-require-gpu to silence this.")


@task
def run_local_model(model: str, input_path: str, output_dir: str,
                    progress_id, start: float, end: float) -> str:
    logger = get_run_logger()
    config = resolve_local_model(model)
    cmd = [sys.executable, str(ROOT / "runners" / "llamacpp_runner.py"),
           "--input", input_path, "--model", model, "--output", output_dir]

    def on_line(line: str) -> None:
        pct = _parse_progress(line)
        if pct is not None and progress_id is not None:
            update_progress_artifact(progress_id, progress=start + (end - start) * pct / 100,
                                     description=f"{model}: {pct:.0f}%")

    _run_subprocess(cmd, on_line, logger)
    return str(sorted((Path(output_dir)).glob(f"{config.result_basename}-*.json"),
                      key=lambda p: p.stat().st_mtime)[-1])


@task
def run_gemini(model: str, input_path: str, output_dir: str,
               progress_id, start: float, end: float) -> str:
    logger = get_run_logger()
    cmd = [sys.executable, str(ROOT / "runners" / "gemini_runner.py"),
           "--input", input_path, "--model", model, "--output", output_dir,
           "--output-basename", "gemini"]

    def on_line(line: str) -> None:
        pct = _parse_progress(line)
        if pct is not None and progress_id is not None:
            update_progress_artifact(progress_id, progress=start + (end - start) * pct / 100,
                                     description=f"gemini: {pct:.0f}%")

    _run_subprocess(cmd, on_line, logger)
    return str(sorted(Path(output_dir).glob("gemini-*.json"),
                      key=lambda p: p.stat().st_mtime)[-1])


def export_agreements_csv(agreements: list[dict], out_path: Path) -> Path:
    import pandas as pd

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for rec in agreements:
        flat = {TASK.columns.id: rec.get(TASK.columns.id, "")}
        flat.update(rec.get("agreed_values", {}))
        for key in (*TASK.columns.preserve, *(f.name for f in TASK.carry_fields)):
            flat[key] = rec.get(key, "")
        rows.append(flat)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


@flow(name="llm-ensemble")
def ensemble_workflow(
    input_path: str,
    *,
    local_models: list[str] | None = None,
    use_gemini: bool = False,
    gemini_model: str | None = None,
    require_gpu: bool = True,
) -> dict:
    logger = get_run_logger()
    local_models = list(DEFAULT_LOCAL_MODELS if local_models is None else local_models)
    _validate_model_plan(local_models, use_gemini=use_gemini)
    MODEL_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    progress_id = create_progress_artifact(
        progress=0.0, key=f"progress-{runtime_flow_run.id or 'local'}",
        description="Pipeline started.",
    )
    progress_id = cast(UUID, progress_id)

    if require_gpu:
        check_gpu(warn=logger.warning)
    update_progress_artifact(progress_id, progress=5.0, description="GPU check complete.")

    runs: list[tuple[str, str]] = [("llamacpp", m) for m in local_models]
    if use_gemini:
        runs.append(("gemini", gemini_model or os.getenv("GEMINI_MODEL") or "gemini-2.5-flash-lite"))

    model_files: list[str] = []
    budget_start, budget_end = 5.0, 90.0
    segment = (budget_end - budget_start) / len(runs)
    for i, (kind, model) in enumerate(runs):
        seg_start = budget_start + i * segment
        seg_end = seg_start + segment
        if kind == "llamacpp":
            path = run_local_model(model, input_path, str(MODEL_OUTPUTS_DIR),
                                   progress_id, seg_start, seg_end)
        else:
            path = run_gemini(model, input_path, str(MODEL_OUTPUTS_DIR),
                              progress_id, seg_start, seg_end)
        model_files.append(path)
        logger.info(f"{model} -> {path}")

    agreements, review_queue = compare(TASK, model_files, majority_when_odd=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    agreements_path = RESULTS_DIR / f"agreements-{stamp}.json"
    review_path = RESULTS_DIR / f"review_queue-{stamp}.json"
    save_json(agreements, agreements_path)
    save_json(review_queue, review_path)
    update_progress_artifact(progress_id, progress=95.0, description="Voting complete.")

    csv_path = export_agreements_csv(agreements, RESULTS_DIR / f"agreements-{stamp}.csv")
    update_progress_artifact(progress_id, progress=100.0, description="Done.")

    create_markdown_artifact(
        markdown=(
            "## Ensemble run summary\n\n"
            f"- Models: **{len(model_files)}**\n"
            f"- Agreements: **{len(agreements)}**\n"
            f"- Review queue: **{len(review_queue)}**\n"
        ),
        key=f"summary-{runtime_flow_run.id or 'local'}",
        description="Agreement vs. review-queue counts.",
    )

    return {
        "input": input_path,
        "model_outputs": model_files,
        "agreements": str(agreements_path),
        "review_queue": str(review_path),
        "agreements_csv": str(csv_path),
        "agreement_count": len(agreements),
        "review_count": len(review_queue),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the LLM ensemble pipeline.")
    ap.add_argument("--input", required=True, help="Path to the input .csv/.xlsx file")
    ap.add_argument("--models", nargs="+", default=None, help="Override the local llama.cpp model config names")
    ap.add_argument("--use-gemini", action="store_true", help="Also run a hosted Gemini model")
    ap.add_argument("--gemini-model", default=None)
    ap.add_argument("--no-require-gpu", action="store_true", help="Skip the GPU check")
    args = ap.parse_args()

    local_models = list(DEFAULT_LOCAL_MODELS if args.models is None else args.models)
    try:
        _preflight_cli_args(local_models, use_gemini=args.use_gemini)
    except ValueError as exc:
        ap.exit(2, f"error: {exc}\n")

    result = ensemble_workflow(
        args.input,
        local_models=local_models,
        use_gemini=args.use_gemini,
        gemini_model=args.gemini_model,
        require_gpu=not args.no_require_gpu,
    )
    print(result)


if __name__ == "__main__":
    main()
