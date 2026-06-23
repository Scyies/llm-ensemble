"""Task configuration for the LLM ensemble.

This is the ONE file you edit to adapt the ensemble to your own use case.
Everything else (runners, voting, orchestration) is task-agnostic and reads
from the ``TASK`` object defined at the bottom of this module.

The shipped example is an **AG News topic classification** task, but the same engine
works for support-ticket triage, sentiment analysis, content moderation, document routing, or any
text-classification problem where you want several models to vote.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FieldSpec:
    """A single field the models must return for every input row.

    ``allowed`` lists the canonical values for a categorical field; leave it
    empty for free-form text. ``vote`` decides whether the ensemble must reach
    consensus on this field (categorical labels) or simply carry it through
    (summaries, rationales).
    """

    name: str
    allowed: tuple[str, ...] = ()
    vote: bool = True
    description: str = ""


@dataclass(frozen=True)
class ColumnConfig:
    """How to read the input table."""

    text: str                              # column holding the text to classify
    id: str                                # unique identifier column
    preserve: tuple[str, ...] = ()         # extra columns copied to the output
    # Optional alias lists for resilient header matching (case/accent-insensitive).
    aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskConfig:
    """The task *schema*: what to read and what fields the models must return.

    Prompts (system + instruction, per model) live in ``prompts.py`` so the
    schema and the wording stay decoupled.
    """

    name: str
    description: str
    columns: ColumnConfig
    fields: tuple[FieldSpec, ...]

    @property
    def vote_fields(self) -> tuple[FieldSpec, ...]:
        return tuple(f for f in self.fields if f.vote)

    @property
    def carry_fields(self) -> tuple[FieldSpec, ...]:
        return tuple(f for f in self.fields if not f.vote)

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields)


# ---------------------------------------------------------------------------
# Default task: AG News topic classification
#
# AG News is a classic 4-class news-topic benchmark. The engine supports any
# number of voted fields (see the multi-field tests); this task uses a single
# `topic` field. Swap this block — or point `fetch_dataset.py` at another set —
# to benchmark a different task without touching the engine.
# ---------------------------------------------------------------------------

# AG News integer labels -> canonical names used throughout the project.
AG_NEWS_LABELS = ("WORLD", "SPORTS", "BUSINESS", "SCI_TECH")

TASK = TaskConfig(
    name="ag_news_topic",
    description="Classify a news snippet into one of four AG News topics.",
    columns=ColumnConfig(
        text="text",
        id="id",
        preserve=(),
        aliases={
            "id": ("id", "row_id", "index"),
            "text": ("text", "body", "headline", "description"),
        },
    ),
    fields=(
        FieldSpec(
            name="topic",
            allowed=AG_NEWS_LABELS,
            vote=True,
            description="The news topic.",
        ),
    ),
)
