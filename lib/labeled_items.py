"""Hand-labeled items for the extraction study, read one split at a time.

Three files under artifacts/labeling/ feed this module:

* items.json: the items shown on the labeling page (`uv run select-items`).
* labels.json: the labels saved on that page, exported as a JSON list.
* split.json: {"train": [keys], "test": [keys]}, drawn once after labeling.

Optimizers only ever ask for "train". The test split is read only when the
final prompts are compared, so nothing is tuned on it.

Example:
    train = load_labeled_items("train")
    tune, validate = split_train_validation(train)
    train[0].item["title"], train[0].gold.maturity
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from lib.extraction_metric import Extraction

LABELING_DIR = Path(__file__).parent.parent / "artifacts" / "labeling"
ITEMS_PATH = LABELING_DIR / "items.json"
LABELS_PATH = LABELING_DIR / "labels.json"
SPLIT_PATH = LABELING_DIR / "split.json"


@dataclass(frozen=True)
class LabeledItem:
    item: dict
    gold: Extraction


def _read_json(path: Path, how_to_make_it: str) -> dict | list:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. {how_to_make_it}")
    return json.loads(path.read_text())


def load_labeled_items(split: Literal["train", "test"]) -> list[LabeledItem]:
    """Labeled items of one split, in split-file order; skipped items are left out."""
    items = _read_json(ITEMS_PATH, "Run: uv run select-items")
    labels = _read_json(LABELS_PATH, "Export the labels saved on the labeling page.")
    split_keys = _read_json(SPLIT_PATH, "Draw the train/test split once labeling is done.")[split]

    items_by_key = {item["key"]: item for item in items}
    labels_by_key = {label["key"]: label for label in labels if label["status"] == "labeled"}
    return [
        LabeledItem(item=items_by_key[key], gold=Extraction.from_label(labels_by_key[key]))
        for key in split_keys
        if key in labels_by_key
    ]


def split_train_validation(
    items: list[LabeledItem], validation_fraction: float = 0.3, seed: int = 42
) -> tuple[list[LabeledItem], list[LabeledItem]]:
    """Seeded split of the train items into items to tune on and items to check progress on."""
    shuffled = items.copy()
    random.Random(seed).shuffle(shuffled)
    n_validation = max(1, round(len(shuffled) * validation_fraction))
    return shuffled[n_validation:], shuffled[:n_validation]
