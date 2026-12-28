"""Tests for the labeling-item selection (steps/select_label_items.py)."""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from steps import select_label_items as select_items

LONG_AI_TEXT = "We train a language model and evaluate the model on reasoning. " * 5


@pytest.mark.parametrize("title,content,expected", [
    ("New iPad Air, powered by M4", "Apple introduces a thinner tablet with a faster chip. " * 5, False),
    ("$96 3D-printed rocket", "A hobby project with a cheap sensor and a launcher. " * 5, False),
    ("Claude Code daily benchmarks", "", True),
    ("A study of retrieval", LONG_AI_TEXT, True),
])
def test_is_about_ai(title, content, expected):
    assert select_items.is_about_ai(title, content) is expected


def _item(index: int, snapshot_id: str, source_type: str, content: str = LONG_AI_TEXT) -> dict:
    return {"id": f"{source_type}:{snapshot_id}:{index}", "snapshot_id": snapshot_id,
            "source_type": source_type, "title": f"Item {index}", "content": content}


def test_select_balances_groups_and_drops_short_items():
    items = [_item(i, snap, src) for snap in ("A", "B") for src in ("arxiv", "hackernews") for i in range(5)]
    items.append(_item(99, "A", "arxiv", content="too short"))

    selected = select_items.select(items, per_group=3, rng=random.Random(0))

    assert len(selected) == 2 * 2 * 3
    assert all(item["content"] == LONG_AI_TEXT for item in selected)
    groups = {(item["snapshot_id"], item["source_type"]) for item in selected}
    assert len(groups) == 4
