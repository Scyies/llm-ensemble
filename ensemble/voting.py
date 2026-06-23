"""Compare model outputs and split them into agreements and a review queue.

Voting is generic: every field marked ``vote=True`` in the task config must
reach consensus. Consensus is *unanimous* by default, or a strict *majority*
when the number of models is odd and ``majority_when_odd`` is enabled. A row
where every vote field reaches consensus (and no model errored) is an
agreement; anything else goes to the human review queue.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from config import TaskConfig
from ensemble.json_io import load_json
from ensemble.tabular_io import cell_to_str
from ensemble.validation import normalize_field


def _index_by_id(rows: list[Any], id_key: str, source: str) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    positions: dict[str, int] = {}
    missing: list[int] = []
    duplicates: list[tuple[str, int, int]] = []
    for pos, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            continue
        rid = cell_to_str(row.get(id_key, ""))
        if not rid:
            missing.append(pos)
        elif rid in index:
            duplicates.append((rid, positions[rid], pos))
        else:
            index[rid] = row
            positions[rid] = pos
    if missing or duplicates:
        details: list[str] = []
        if missing:
            details.append(f"missing row id at records {', '.join(map(str, missing[:10]))}")
        details.extend(
            f"Duplicate row id {rid!r} at records {first} and {again}"
            for rid, first, again in duplicates[:10]
        )
        raise ValueError(f"Invalid model output {source}: " + "; ".join(details))
    return index


def _resolve_consensus(
    values: dict[str, Any],
    *,
    use_majority: bool,
) -> tuple[bool, str | None, str]:
    """Return (reached, winning_value, basis) for one field across models."""
    present = {name: str(v).strip() for name, v in values.items() if str(v).strip()}
    total = len(values)
    if len(present) < total or not present:
        return False, None, "missing_value"
    distinct = set(present.values())
    if len(distinct) == 1:
        return True, next(iter(distinct)), "unanimous"
    if use_majority:
        winner, freq = Counter(present.values()).most_common(1)[0]
        if freq > total / 2:
            return True, winner, "majority"
    return False, None, "no_consensus"


def compare(
    task: TaskConfig,
    model_files: Sequence[str | Path],
    *,
    majority_when_odd: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare per-model JSON files. Returns (agreements, review_queue)."""
    paths = [Path(p) for p in model_files]
    if len(paths) < 2:
        raise ValueError("Provide at least two model output files to compare.")

    id_key = task.columns.id
    names = [p.stem for p in paths]
    duplicate_names = [name for name, count in Counter(names).items() if count > 1]
    if duplicate_names:
        joined = ", ".join(repr(name) for name in duplicate_names)
        raise ValueError(
            "Model output file stems must be unique because they identify models. "
            f"Duplicate stem(s): {joined}"
        )
    datasets = {}
    for p in paths:
        rows = load_json(p)
        if not isinstance(rows, list):
            raise ValueError(f"Invalid model output {p}: expected a JSON list.")
        datasets[p.stem] = _index_by_id(rows, id_key, str(p))

    all_ids: set[str] = set()
    for index in datasets.values():
        all_ids.update(index)

    use_majority = majority_when_odd and len(names) % 2 == 1
    agreements: list[dict[str, Any]] = []
    review_queue: list[dict[str, Any]] = []

    for rid in sorted(all_ids):
        records = {name: datasets[name].get(rid) for name in names}
        present_in = {name: rec is not None for name, rec in records.items()}
        any_error = any(
            isinstance(rec, dict) and bool(rec.get("error"))
            for rec in records.values()
            if rec is not None
        )

        common = _carry_common(task, records, rid, present_in)
        agreed: dict[str, str] = {}
        differences: dict[str, dict[str, Any]] = {}
        basis_used = "unanimous"

        for spec in task.vote_fields:
            values = {
                name: normalize_field(task, spec.name, rec.get(spec.name) if isinstance(rec, dict) else None)
                for name, rec in records.items()
            }
            reached, winner, basis = _resolve_consensus(values, use_majority=use_majority)
            if reached:
                agreed[spec.name] = winner or ""
                if basis == "majority":
                    basis_used = "majority"
            else:
                differences[spec.name] = {**values, "_reason": basis}

        if any_error or differences:
            review_queue.append({
                **common,
                "differences": differences,
                "any_error": any_error,
                "errors_by_model": _errors_by_model(records),
                "text_by_model": _text_by_model(task, records),
            })
        else:
            agreements.append({
                **common,
                "agreed_values": agreed,
                "agreement_basis": basis_used,
            })

    return agreements, review_queue


def _carry_common(
    task: TaskConfig,
    records: dict[str, dict[str, Any] | None],
    rid: str,
    present_in: dict[str, bool],
) -> dict[str, Any]:
    common: dict[str, Any] = {task.columns.id: rid, "present_in": present_in}
    # Carry preserved columns and non-voted fields from the first model that has them.
    carry_keys = list(task.columns.preserve) + [f.name for f in task.carry_fields]
    for key in carry_keys:
        for rec in records.values():
            if isinstance(rec, dict) and str(rec.get(key, "") or "").strip():
                common[key] = rec[key]
                break
        common.setdefault(key, "")
    return common


def _text_by_model(task: TaskConfig, records: dict[str, dict[str, Any] | None]) -> dict[str, str]:
    text_key = task.columns.text
    out: dict[str, str] = {}
    for name, rec in records.items():
        out[name] = str(rec.get(text_key, "") or "") if isinstance(rec, dict) else ""
    return out


def _errors_by_model(records: dict[str, dict[str, Any] | None]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, rec in records.items():
        if isinstance(rec, dict) and rec.get("error"):
            out[name] = str(rec["error"])
    return out
