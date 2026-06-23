"""Persist evaluation runs and maintain a leaderboard.

Layout (under ``eval_results/``):
  runs/<timestamp>_<kind>_<slug>.json   full detail per run (gitignored)
  leaderboard.jsonl                      one summary line per run (tracked)
  leaderboard.md                         rendered table (tracked)

Keeping the leaderboard in git gives you a visible history of how models and
prompt changes scored over time.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "eval_results"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "run"


def save_run(record: dict[str, Any], *, results_dir: str | Path = DEFAULT_DIR) -> Path:
    """Write the full run record and append its summary to the leaderboard."""
    results_dir = Path(results_dir)
    runs_dir = results_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    ts = record.get("timestamp") or datetime.now().isoformat(timespec="seconds")
    record.setdefault("timestamp", ts)
    fname = f"{ts.replace(':', '').replace('-', '')}_{record['kind']}_{_slug(record['label'])}.json"
    run_path = _unique_path(runs_dir / fname)
    with run_path.open("w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    _append_leaderboard(record, results_dir)
    return run_path


def _unique_path(path: Path) -> Path:
    """Avoid clobbering detail files for repeated runs in the same second."""
    if not path.exists():
        return path
    for i in range(2, 10_000):
        candidate = path.with_name(f"{path.stem}-{i}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Too many duplicate run files for {path.name}")


def _summary_row(record: dict[str, Any]) -> dict[str, Any]:
    row = {
        "timestamp": record["timestamp"],
        "kind": record["kind"],
        "label": record["label"],
        "model": record.get("model") or ",".join(record.get("models", [])),
        "prompt_hash": record.get("prompt_hash", ""),
        "n": record["metrics"].get("n"),
    }
    metrics = record["metrics"]
    if record["kind"] == "single":
        row["exact_match"] = metrics["exact_match"]["accuracy"]
        for field, stats in metrics["per_field"].items():
            row[f"acc_{field}"] = stats["accuracy"]
        row["errors"] = metrics.get("errors", 0)
    else:  # ensemble
        row["coverage"] = metrics["coverage"]
        row["agreed_accuracy"] = metrics["agreed_accuracy"]
        row["review_rate"] = metrics["review_rate"]
    return row


def _append_leaderboard(record: dict[str, Any], results_dir: Path) -> None:
    jsonl = results_dir / "leaderboard.jsonl"
    with jsonl.open("a", encoding="utf-8") as f:
        f.write(json.dumps(_summary_row(record), ensure_ascii=False) + "\n")
    render_leaderboard(results_dir)


def load_leaderboard(results_dir: str | Path = DEFAULT_DIR) -> list[dict[str, Any]]:
    jsonl = Path(results_dir) / "leaderboard.jsonl"
    if not jsonl.exists():
        return []
    return [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]


def render_leaderboard(results_dir: str | Path = DEFAULT_DIR) -> str:
    """Render leaderboard.jsonl into a markdown table and write leaderboard.md."""
    rows = load_leaderboard(results_dir)
    if not rows:
        return ""
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)

    def fmt(value: Any) -> str:
        return f"{value:.3f}" if isinstance(value, float) else ("" if value is None else str(value))

    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = "\n".join("| " + " | ".join(fmt(row.get(c)) for c in columns) + " |" for row in rows)
    table = f"# Evaluation leaderboard\n\n{header}\n{sep}\n{body}\n"

    (Path(results_dir) / "leaderboard.md").write_text(table, encoding="utf-8")
    return table
