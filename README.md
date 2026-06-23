# LLM Ensemble

![CI](https://github.com/Scyies/llm-ensemble/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A production-shaped **multi-model LLM ensemble** for text classification. Several
models classify each row independently, the ensemble **votes** field-by-field,
and only rows where the models **agree** are auto-accepted — everything else is
routed to a **human review queue**. Orchestrated with [Prefect](https://www.prefect.io/).

It mixes **local models** (served by [llama.cpp](https://github.com/ggml-org/llama.cpp))
with an optional **hosted model** (Google Gemini), so you get the cost/privacy
of local inference with the option to add a stronger model as a tie-breaker.

> The default task is **[AG News](https://huggingface.co/datasets/fancyzhx/ag_news) topic
> classification** (a standard 4-class benchmark), but the engine is
> task-agnostic — point it at your own data and edit one config file.

> **About this project.** This is a public, self-contained reference
> implementation of a multi-LLM ensemble pattern I designed and deployed in
> production for high-volume document classification in a regulated,
> privacy-sensitive domain — where **100% local inference** (no data leaving the
> environment) was a hard requirement. To keep it shareable it runs on a public
> benchmark with synthetic example data, and contains **no proprietary data or
> business logic**. The production system's real-world impact is summarized on my
> résumé; this repo is about the architecture and engineering behind it.

---

## Why an ensemble?

A single mid-size model is cheap but noisy. Running three of them and keeping
only the answers they agree on turns "one unreliable model" into a
**precision-first pipeline with a built-in confidence signal**: agreement =
high confidence (ship it), disagreement = low confidence (a human looks at it).

```
                ┌─────────────┐
   input.csv ──▶│  Model A    │──┐
                └─────────────┘  │
                ┌─────────────┐  │   ┌────────────┐   agree ──▶ agreements.csv
            ──▶ │  Model B    │──┼──▶│   Voting   │
                └─────────────┘  │   └────────────┘   disagree ─▶ review_queue.json
                ┌─────────────┐  │
            ──▶ │  Model C    │──┘
                └─────────────┘
```

---

## Features

- **Pluggable models** — local GGUF files from [`models.py`](models.py), plus optional Gemini.
- **Field-by-field voting** — unanimous by default, strict majority when the model count is odd.
- **Human-in-the-loop** — disagreements and model errors land in a review queue instead of being silently guessed.
- **Resilient JSON parsing** — handles fenced code blocks, trailing commas, and chatty models that wrap JSON in prose.
- **Config-driven** — the task (columns, labels, allowed values, prompt) lives in [`config.py`](config.py); the engine never hard-codes a domain.
- **Prefect orchestration** — progress artifacts, a run summary, and a dashboard, with no server required for local runs.
- **CSV or Excel** input, header-tolerant (case/accent-insensitive column matching).

---

## Project layout

```
config.py                 # task SCHEMA: columns + fields + allowed values
models.py                 # local GGUF model config
prompts.py                # task PROMPTS: system + instruction, per model
pipeline.py               # Prefect flow: run models → vote → export
evaluate.py               # benchmark models / prompts against a golden set
ensemble/
  tabular_io.py           # CSV/Excel loading + header resolution
  json_io.py              # resilient JSON extraction + persistence
  preprocess.py           # light, domain-neutral text cleanup
  validation.py           # normalize + validate model output vs schema
  voting.py               # generic per-field majority voting
runners/
  llamacpp_runner.py      # local inference via llama.cpp
  gemini_runner.py        # hosted inference (optional)
evaluation/
  golden.py / metrics.py / store.py
  golden_set.csv          # labeled reference set (small, offline)
scripts/fetch_dataset.py  # download the full AG News benchmark from Hugging Face
examples/sample_news.csv
Dockerfile / docker-compose.yml   # containerized orchestrator + local GGUF inference
tests/                    # voting, parsing, metrics, prompts (no model needed)
```

---

## Quickstart

```powershell
pip install -r requirements.txt

# Point the model config at your GGUF files.
# You can also copy .env.example to .env and edit the LLAMACPP_* values there.
$env:LLAMACPP_QWEN_MODEL_PATH = "models/qwen2.5-7b-instruct-q4_K_M.gguf"
$env:LLAMACPP_LLAMA31_MODEL_PATH = "models/llama3.1-8b-instruct-q4_K_M.gguf"
$env:LLAMACPP_GEMMA2_MODEL_PATH = "models/gemma2-9b-instruct-q4_K_M.gguf"

# Run the whole pipeline on the bundled example
python pipeline.py --input examples/sample_news.csv
```

GPUs are auto-detected across vendors — **NVIDIA** (CUDA), **AMD** (ROCm or the
Vulkan backend, the usual path on Windows), and **Apple** (Metal). Runtime
offload is controlled with `LLAMACPP_N_GPU_LAYERS` (default `-1`). No GPU? Add
`--no-require-gpu` and set `LLAMACPP_N_GPU_LAYERS=0` (small models run on CPU,
just slower).

Want the Gemini tie-breaker too? Copy `.env.example` to `.env`, set
`GEMINI_API_KEY`, then:

```bash
python pipeline.py --input examples/sample_news.csv --use-gemini
```

Outputs land in `results/`:
- `agreements-<d>-<m>.json` / `.csv` — auto-accepted rows
- `review_queue-<d>-<m>.json` — rows needing a human, with each model's answer

### Prefect dashboard (optional)

```bash
prefect server start          # then open http://127.0.0.1:4200
```

### Run a single model

```bash
python runners/llamacpp_runner.py --input examples/sample_news.csv --model qwen2.5 --model-path models/qwen2.5-7b-instruct-q4_K_M.gguf
python runners/gemini_runner.py --input examples/sample_news.csv
```

### Local model config

Local ensemble members are configured in [`models.py`](models.py). Each entry
has a logical name (`qwen2.5`), a GGUF path env var, an output basename, and
runtime options such as context length and GPU layer offload. To add a new local
model, add a `LlamaCppModelConfig`, include its name in
`DEFAULT_LOCAL_MODEL_NAMES`, and point its `LLAMACPP_*_MODEL_PATH` at a GGUF
file.

The three default members are ordinary 4-bit (`Q4_K_M`) GGUF quants — grab them
from Hugging Face and point each env var at the downloaded file:

| Name | GGUF source (Hugging Face) | Path env var |
| --- | --- | --- |
| `qwen2.5` | [bartowski/Qwen2.5-7B-Instruct-GGUF](https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF) | `LLAMACPP_QWEN_MODEL_PATH` |
| `llama3.1` | [bartowski/Meta-Llama-3.1-8B-Instruct-GGUF](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF) | `LLAMACPP_LLAMA31_MODEL_PATH` |
| `gemma2` | [bartowski/gemma-2-9b-it-GGUF](https://huggingface.co/bartowski/gemma-2-9b-it-GGUF) | `LLAMACPP_GEMMA2_MODEL_PATH` |

Any other GGUF works the same way: pick a model name, set
`LLAMACPP_<NAME>_MODEL_PATH`, and pass it via `--models`. The ensemble needs at
least two **distinct** members (or one local model plus `--use-gemini`).

---

## Docker

The container runs the orchestrator and local GGUF inference directly. Mount
your model files into `/app/models`, or set the `LLAMACPP_*_MODEL_PATH` values
to the mounted locations.

```bash
docker compose run --rm ensemble
# ...or any other entrypoint:
docker compose run --rm ensemble evaluate.py --show-leaderboard
```

Plain Docker without compose:

```bash
docker build -t llm-ensemble .
docker run --rm \
  -e LLAMACPP_QWEN_MODEL_PATH=models/qwen2.5-7b-instruct-q4_K_M.gguf \
  -v "$PWD/models:/app/models" \
  -v "$PWD/results:/app/results" \
  llm-ensemble pipeline.py --input examples/sample_news.csv --no-require-gpu
```

---

## Adapt it to your task

The task **schema** lives in [`config.py`](config.py): your columns, the fields
the models must return, which fields are **voted** vs. carried, and the allowed
values. (Wording lives separately in [`prompts.py`](prompts.py) — see below.)

```python
TASK = TaskConfig(
    name="my_task",
    description="...",
    columns=ColumnConfig(text="text", id="id", preserve=("source",)),
    fields=(
        FieldSpec("label", allowed=("A", "B", "C"), vote=True),
        FieldSpec("rationale", vote=False),  # carried, not voted
    ),
)
```

The runners, voting, evaluation, and pipeline pick this up automatically — no
other changes needed. The default prompt regenerates itself from this schema.

---

## Prompts (per model)

Prompts live in [`prompts.py`](prompts.py), separate from the schema. The
**default** instruction is generated from your field config, so it always lists
the right keys and allowed values:

```text
Rules:
1. `topic` must be one of: WORLD, SPORTS, BUSINESS, SCI_TECH.
2. Return ONLY a JSON object with exactly these keys: topic.
...
```

Smaller, non-English, or reasoning models often need different phrasing. Give
any model its own **system + instruction** via the registry — keyed by the
configured model name:

```python
MODEL_PROMPTS = {
    "gemma2": PromptSpec(
        system="You are a classification assistant. Output only JSON, no prose.",
        instruction=auto_instruction(TASK) + "\n\nReturn a single line of JSON.",
    ),
}
```

Each prompt has a stable `hash()`; the evaluation harness records it so you can
tell which wording produced which scores.

---

## Evaluation (golden set)

Benchmark new models and prompt changes against a fixed, labeled set so changes
are measured, not guessed. A small offline golden set is committed
([`evaluation/golden_set.csv`](evaluation/golden_set.csv)); for real numbers,
pull the full AG News benchmark first:

```bash
pip install datasets
python scripts/fetch_dataset.py --n 200      # writes evaluation/golden_set.csv
```

```bash
# Score a single model against the golden set
python evaluate.py --model qwen2.5 --model-path models/qwen2.5-7b-instruct-q4_K_M.gguf

# Tag a prompt experiment so it shows up labeled in the leaderboard
python evaluate.py --model qwen2.5 --label "v2-stricter-prompt"

# Score the whole ensemble: coverage (auto-accept rate) + precision on agreed rows
python evaluate.py --ensemble --models qwen2.5 llama3.1

# Print the accumulated leaderboard
python evaluate.py --show-leaderboard
```

**Single-model** report: per-field accuracy + exact-match + error count.
**Ensemble** report: coverage, agreed-accuracy (precision when models agree),
and review-rate — the numbers that matter for a precision-first pipeline.

Every run is written to `eval_results/` and appended to a markdown leaderboard.
Full per-row detail (`eval_results/runs/`) is kept locally for debugging.

---

## Results

> ℹ️ **Illustrative — regenerate on your machine.** These figures are a sample
> of the output format, not a benchmark claim. Run the commands above with your
> models to populate real numbers, then commit `eval_results/leaderboard.md`.

| kind | model | n | exact_match | coverage | agreed_accuracy | review_rate |
| --- | --- | --- | --- | --- | --- | --- |
| single | qwen2.5 | 200 | 0.86 | — | — | — |
| single | llama3.1 | 200 | 0.82 | — | — | — |
| **ensemble** | qwen2.5 + llama3.1 + gemma2 | 200 | — | **0.78** | **0.96** | **0.22** |

The ensemble row is the headline: the models **agreed on 78%** of rows
(coverage) and were **96% accurate** when they did (agreed-accuracy), leaving
just **22%** for a human — higher precision than any single model, with an
explicit, measured review pile.

---

## Tests & CI

```bash
pip install -e ".[dev]"   # pytest + ruff + mypy
pytest
ruff check .
mypy config.py prompts.py pipeline.py evaluate.py ensemble runners evaluation tests
```

The tests cover the voting logic (unanimous / majority / disagreement / errors),
the resilient JSON parser, the evaluation metrics, and prompt resolution — no
model or network required. They run on every push via [GitHub Actions](.github/workflows/ci.yml).

---

## License

[MIT](LICENSE)
