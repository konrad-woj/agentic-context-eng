"""Tests for reading hand labels one split at a time (lib/labeled_items.py)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from lib import labeled_items


def _label(key: str, status: str = "labeled") -> dict:
    return {"key": key, "status": status, "maturity": "research", "results": [], "github_url": ""}


@pytest.fixture
def labeling_dir(tmp_path, monkeypatch):
    items = [{"key": k, "title": k, "source": "arXiv cs.CL", "date": "2026-01-20", "content": "x"} for k in "abcd"]
    labels = [_label("a"), _label("b", status="skipped"), _label("c"), _label("d")]
    split = {"train": ["a", "b", "c"], "test": ["d"]}
    for name, data in (("items", items), ("labels", labels), ("split", split)):
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
        monkeypatch.setattr(labeled_items, f"{name.upper()}_PATH", tmp_path / f"{name}.json")
    return tmp_path


def test_train_split_excludes_test_and_skipped_items(labeling_dir):
    train = labeled_items.load_labeled_items("train")
    assert [x.item["key"] for x in train] == ["a", "c"]
    assert [x.item["key"] for x in labeled_items.load_labeled_items("test")] == ["d"]


def test_missing_split_says_what_to_do(labeling_dir):
    (labeling_dir / "split.json").unlink()
    with pytest.raises(FileNotFoundError, match="split"):
        labeled_items.load_labeled_items("train")


def test_train_validation_split_is_seeded_and_disjoint(labeling_dir):
    items = labeled_items.load_labeled_items("train") * 5
    first = labeled_items.split_train_validation(items)
    assert first == labeled_items.split_train_validation(items)
    tune, validate = first
    assert len(tune) + len(validate) == len(items) and len(validate) == 3
