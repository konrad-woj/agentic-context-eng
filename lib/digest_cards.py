"""The shared digest: one item pool per snapshot, one card layout, one prompt.

Both readers and every arm see the same pool of items and write the same card
layout. Arms differ only in the context block added to the prompt, so a
difference in ratings can only come from that context.

Example:
    pool = study_pool(snapshot)
    messages = digest_messages("alex", pool, added_context="- Alex skips funding news")
    cards = parse_cards(reply_text, pool)
"""

from __future__ import annotations

import random
import re
from dataclasses import asdict, dataclass

from steps.select_label_items import MIN_CONTENT_CHARS, is_about_ai, snapshot_items

POOL_PER_SOURCE_TYPE = 13         # 3 source types × 13 ≈ 40 items per snapshot
POOL_SEED = 7
ITEM_CONTENT_CHARS = 800
CARDS_PER_DIGEST = 8

# Deliberately thin: what a reader wants has to come from the added context.
READER_ROLES = {
    "alex": "Alex, a senior ML engineer",
    "jordan": "Jordan, a VP of Engineering",
}

CARD_FIELDS = ("ITEM", "TITLE", "WHAT", "MATURITY", "RESULTS", "CODE", "WHY")

_CARD_FORMAT = """---CARD---
ITEM: <the item's key, copied exactly>
TITLE: <title, max 80 characters>
WHAT: <one sentence: what this is>
MATURITY: <research | beta | production | not_tech>
RESULTS: <(benchmark, number); ... from the item, or none>
CODE: <https://github.com/<owner>/<repo> from the item, or none>
WHY: <one sentence: why it matters to this reader>
---END---"""


@dataclass(frozen=True)
class Card:
    item: str
    title: str
    what: str
    maturity: str
    results: str
    code: str
    why: str

    def to_text(self) -> str:
        """The card as a reader sees it: every field but the item key."""
        return (
            f"TITLE: {self.title}\nWHAT: {self.what}\nMATURITY: {self.maturity}\n"
            f"RESULTS: {self.results}\nCODE: {self.code}\nWHY: {self.why}"
        )

    def to_dict(self) -> dict:
        return asdict(self)


def study_pool(snapshot: dict) -> list[dict]:
    """A seeded sample of AI items with real text, up to 13 per source type, shuffled."""
    rng = random.Random(f"{POOL_SEED}-{snapshot['snapshot_id']}")
    eligible = [
        item for item in snapshot_items(snapshot)
        if len(item["content"]) >= MIN_CONTENT_CHARS and is_about_ai(item["title"], item["content"])
    ]
    pool = []
    for source_type in ("arxiv", "hackernews", "blog"):
        group = [item for item in eligible if item["source_type"] == source_type]
        pool.extend(rng.sample(group, min(POOL_PER_SOURCE_TYPE, len(group))))
    rng.shuffle(pool)
    return pool


def _item_block(item: dict) -> str:
    content = item["content"][:ITEM_CONTENT_CHARS]
    return f"KEY: {item['key']}\nSOURCE: {item['source']} | {item['date']}\nTITLE: {item['title']}\n{content}"


def digest_messages(persona: str, pool: list[dict], added_context: str = "") -> list[dict]:
    reader = READER_ROLES[persona]
    system = (
        f"You write a weekly AI news digest for {reader}.\n"
        f"Pick the {CARDS_PER_DIGEST} items from the pool this reader will find most useful and write "
        f"one card per item, in this exact format, with no text outside the cards:\n\n{_CARD_FORMAT}\n\n"
        "Use only facts stated in the item."
    )
    if added_context:
        system += f"\n\nWhat we know about this reader:\n{added_context}"
    items = "\n\n".join(_item_block(item) for item in pool)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Item pool:\n\n{items}\n\nWrite the digest now."},
    ]


def parse_cards(text: str, pool: list[dict]) -> list[Card]:
    """Cards whose ITEM is a key in the pool, first card per item, at most CARDS_PER_DIGEST."""
    pool_keys = {item["key"] for item in pool}
    cards: dict[str, Card] = {}
    for chunk in text.split("---CARD---")[1:]:
        body = chunk.split("---END---")[0]
        fields = {}
        for line in body.splitlines():
            key, separator, value = line.partition(":")
            key = key.strip().strip("*").upper()
            if separator and key in CARD_FIELDS:
                fields[key] = value.strip()
        key = re.sub(r"[^0-9a-f]", "", fields.get("ITEM", "").lower())
        if key in pool_keys and key not in cards:
            cards[key] = Card(item=key, **{name.lower(): fields.get(name, "") for name in CARD_FIELDS[1:]})
    return list(cards.values())[:CARDS_PER_DIGEST]
