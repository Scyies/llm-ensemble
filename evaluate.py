"""Evaluate models (and the ensemble) against a golden set.

Examples
--------
Single model::

    python evaluate.py --model qwen2.5
    python evaluate.py --model qwen2.5 --label "v2-stricter-prompt"

Ensemble (coverage + precision on agreed rows)::

    python evaluate.py --ensemble --models qwen2.5 llama3.1

Show the accumulated leaderboard::

    python evaluate.py --show-leaderboard

Each run is stored under ``eval_results/`` and appended to the leaderboard, so
you can compare new models or prompt changes against the same fixed set.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import TASK  # noqa: E402
from ensemble.json_io import load_json  # noqa: E402
from ensemble.voting import compare  # noqa: E402
from evaluation.golden import load_golden  # noqa: E402
from evaluation.metrics import score_ensemble, score_predictions  # noqa: E402
from evaluation.store import render_leaderboard, save_run  # noqa: E402
from prompts import resolve_prompt  # noqa: E402

DEFAULT_GOLDEN = ROOT / "evaluation" / "golden_set.csv"
PRED_DIR = ROOT / "eval_results" / "_predictions"


def _run_llamacpp(model: str, golden_path: Path, *, model_path: str | None = None) -> Path:
    from runners import llamacpp_runner

    return llamacpp_runner.run(model, golden_path, PRED_DIR, retry=True, model_path=model_path)


def _run_gemini(model: str, golden_path: Path) -> Path:
    from runners import gemini_runner

    api_key = gemini_runner.resolve_api_key(None)
    if not api_key:
        raise SystemExit("Gemini selected but no API key (set GEMINI_API_KEY).")
    return gemini_runner.run(model, golden_path, PRED_DIR, api_key=api_key, basename=f"gemini-{model}")


def _run_model(model: str, golden_path: Path, *, gemini: bool,
               model_path: str | None = None) -> Path:
    return _run_gemini(model, golden_path) if gemini else _run_llamacpp(model, golden_path, model_path=model_path)


def evaluate_single(model: str, golden_path: Path, *, label: str, gemini: bool,
                    model_path: str | None = None) -> dict:
    golden = load_golden(golden_path, TASK)
    predictions = load_json(_run_model(model, golden_path, gemini=gemini, model_path=model_path))
    metrics, rows = score_predictions(TASK, predictions, golden)
    record = {
        "kind": "single",
        "label": label or model,
        "model": model,
        "prompt_hash": resolve_prompt(model).hash(),
        "golden": str(golden_path),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "metrics": metrics,
        "rows": rows,
    }
    save_run(record)
    return record


def evaluate_ensemble(models: list[str], golden_path: Path, *, label: str,
                      gemini_models: list[str]) -> dict:
    golden = load_golden(golden_path, TASK)
    files: list[str] = []
    for model in models:
        path = _run_gemini(model, golden_path) if model in gemini_models else _run_llamacpp(model, golden_path)
        files.append(str(path))
    agreements, review_queue = compare(TASK, files, majority_when_odd=True)
    metrics, rows = score_ensemble(TASK, agreements, review_queue, golden)
    record = {
        "kind": "ensemble",
        "label": label or "+".join(m.split(":")[0] for m in models),
        "models": models,
        "prompt_hashes": {m: resolve_prompt(m).hash() for m in models},
        "golden": str(golden_path),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "metrics": metrics,
        "rows": rows,
    }
    save_run(record)
    return record


def _print_single(record: dict) -> None:
    m = record["metrics"]
    print(f"\n== {record['model']}  (prompt {record['prompt_hash']}, n={m['n']}) ==")
    for field, stats in m["per_field"].items():
        print(f"  {field:<12} acc {stats['accuracy']:.3f}  ({stats['correct']}/{stats['total']})")
    print(f"  {'exact match':<12} acc {m['exact_match']['accuracy']:.3f}  errors {m['errors']}")


def _print_ensemble(record: dict) -> None:
    m = record["metrics"]
    print(f"\n== ensemble {record['models']}  (n={m['n']}) ==")
    print(f"  coverage         {m['coverage']:.3f}  ({m['agreed']}/{m['n']} auto-accepted)")
    print(f"  agreed accuracy  {m['agreed_accuracy']:.3f}")
    print(f"  review rate      {m['review_rate']:.3f}  ({m['review']} to human)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate models against a golden set.")
    ap.add_argument("--golden", default=str(DEFAULT_GOLDEN), help="Golden set CSV/Excel")
    ap.add_argument("--model", help="Single model to evaluate")
    ap.add_argument("--model-path", default=None, help="GGUF path for a single local llama.cpp model")
    ap.add_argument("--ensemble", action="store_true", help="Evaluate the ensemble of --models")
    ap.add_argument("--models", nargs="+", help="Models for ensemble evaluation")
    ap.add_argument("--gemini", action="store_true", help="Treat --model as a Gemini model")
    ap.add_argument("--gemini-models", nargs="*", default=[], help="Which --models are Gemini models")
    ap.add_argument("--label", default="", help="Name this run (e.g. a prompt version)")
    ap.add_argument("--show-leaderboard", action="store_true", help="Print the leaderboard and exit")
    args = ap.parse_args()

    if args.show_leaderboard:
        print(render_leaderboard() or "No evaluation runs yet.")
        return

    golden_path = Path(args.golden)
    if args.ensemble or (args.models and len(args.models) > 1):
        if not args.models:
            ap.error("--ensemble requires --models")
        record = evaluate_ensemble(args.models, golden_path, label=args.label,
                                   gemini_models=args.gemini_models)
        _print_ensemble(record)
    elif args.model:
        record = evaluate_single(args.model, golden_path, label=args.label, gemini=args.gemini,
                                 model_path=args.model_path)
        _print_single(record)
    else:
        ap.error("provide --model, or --ensemble with --models, or --show-leaderboard")

    print(f"\nLeaderboard: {ROOT / 'eval_results' / 'leaderboard.md'}")


if __name__ == "__main__":
    main()
