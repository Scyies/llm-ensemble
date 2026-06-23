"""Render the leaderboard as a standalone SVG bar chart (no plotting deps).

One bar per run. For single-model runs the bar shows exact-match accuracy; for
ensemble runs it shows agreed-accuracy (precision on auto-accepted rows). The
SVG is written next to the leaderboard so it can be embedded in the README.
"""

from __future__ import annotations

from pathlib import Path

from evaluation.store import DEFAULT_DIR, load_leaderboard


def _primary_metric(row: dict) -> tuple[float, str]:
    if "exact_match" in row and row["exact_match"] is not None:
        return float(row["exact_match"]), "exact match"
    if "agreed_accuracy" in row and row["agreed_accuracy"] is not None:
        return float(row["agreed_accuracy"]), "agreed acc"
    return 0.0, ""


def _esc(text: str) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def render_chart(results_dir: str | Path = DEFAULT_DIR) -> Path | None:
    rows = load_leaderboard(results_dir)
    if not rows:
        return None

    pad_left, pad_top, bar_h, gap, track_w = 200, 48, 22, 14, 360
    width = pad_left + track_w + 70
    height = pad_top + len(rows) * (bar_h + gap) + 24

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'font-family="system-ui, sans-serif" font-size="13">',
        f'<text x="16" y="26" font-size="15" font-weight="600">'
        f'LLM ensemble — leaderboard ({len(rows)} runs)</text>',
    ]

    for i, row in enumerate(rows):
        value, metric = _primary_metric(row)
        y = pad_top + i * (bar_h + gap)
        label = _esc(f"{row.get('label', '')} · {row.get('model', '')}")[:34]
        color = "#2563eb" if row.get("kind") == "single" else "#16a34a"
        parts.append(f'<text x="16" y="{y + bar_h - 6}">{label}</text>')
        parts.append(f'<rect x="{pad_left}" y="{y}" width="{track_w}" height="{bar_h}" '
                     f'rx="4" fill="#e5e7eb"/>')
        parts.append(f'<rect x="{pad_left}" y="{y}" width="{value * track_w:.1f}" height="{bar_h}" '
                     f'rx="4" fill="{color}"/>')
        parts.append(f'<text x="{pad_left + track_w + 8}" y="{y + bar_h - 6}" '
                     f'font-weight="600">{value:.3f}</text>')
        parts.append(f'<text x="{pad_left + 8}" y="{y + bar_h - 6}" fill="#374151" '
                     f'font-size="11">{metric}</text>')

    parts.append("</svg>")
    out = Path(results_dir) / "leaderboard.svg"
    out.write_text("\n".join(parts), encoding="utf-8")
    return out
