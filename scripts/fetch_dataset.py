"""Download a public benchmark from Hugging Face and write it as a golden set.

Defaults to **AG News** (4-class news-topic classification). The output matches
the project's schema (``config.py``): an ``id``/``text`` column plus one column
per voted field holding the correct label.

Usage
-----
    pip install datasets
    python scripts/fetch_dataset.py                 # 200 rows -> evaluation/golden_set.csv
    python scripts/fetch_dataset.py --n 500 --split test
    python scripts/fetch_dataset.py --out data/ag_news_500.csv --n 500

Run once locally; the result is what ``evaluate.py`` scores against. The small
hand-written ``evaluation/golden_set.csv`` checked into the repo lets the tests
and demo run offline without this step.

To benchmark a different task, change the mapping below (and the matching
``TASK`` in ``config.py``).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import AG_NEWS_LABELS  # noqa: E402

DEFAULT_OUT = ROOT / "evaluation" / "golden_set.csv"
# Canonical Hub id. The legacy short id "ag_news" is no longer resolvable by
# recent `datasets`/`huggingface_hub` versions (it tries to load a dataset
# script and fails on the un-namespaced id).
DATASET_ID = "fancyzhx/ag_news"


def fetch_ag_news(n: int, split: str, seed: int, dataset_id: str = DATASET_ID) -> list[dict[str, str]]:
    # Silence the cosmetic Windows symlink-cache warning before importing datasets.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - import guard
        raise SystemExit("Install the loader dependency first:  pip install datasets") from exc

    ds = load_dataset(dataset_id, split=split)
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    rows = []
    for i, row in enumerate(ds, start=1):
        rows.append({
            "id": f"ag-{split}-{i}",
            "text": " ".join(str(row["text"]).split()),
            "topic": AG_NEWS_LABELS[int(row["label"])],
        })
    return rows


def write_csv(rows: list[dict[str, str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "text", "topic"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch a benchmark and write a golden set CSV.")
    ap.add_argument("--n", type=int, default=200, help="Number of rows to sample")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dataset", default=DATASET_ID, help="Hugging Face dataset id")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output CSV path")
    args = ap.parse_args()

    rows = fetch_ag_news(args.n, args.split, args.seed, args.dataset)
    out_path = Path(args.out)
    write_csv(rows, out_path)
    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
