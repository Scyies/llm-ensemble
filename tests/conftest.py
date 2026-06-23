"""Shared fixtures.

The engine tests use a synthetic multi-field task rather than the shipped
``config.TASK`` so they keep exercising multi-field voting regardless of which
default task the project ships.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import ColumnConfig, FieldSpec, TaskConfig


@pytest.fixture
def task() -> TaskConfig:
    return TaskConfig(
        name="test_task",
        description="synthetic two-label task for engine tests",
        columns=ColumnConfig(text="text", id="row_id", preserve=("source",)),
        fields=(
            FieldSpec("label", allowed=("A", "B", "C"), vote=True),
            FieldSpec("severity", allowed=("LOW", "HIGH"), vote=True),
            FieldSpec("note", allowed=(), vote=False),
        ),
    )
