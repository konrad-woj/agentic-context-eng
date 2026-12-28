"""
Pick the items a person labels for the extraction study.

Reads the collected snapshots, keeps items that are about AI and have real
text, and samples the same number per snapshot and source type. The output
is the single copy of each item's text: the labeler and every model arm see
exactly the same content.

Usage:
  uv run select-items

Output:
  artifacts/labeling/items.json
"""

import hashlib
import json
import random
import re
from pathlib import Path

from steps.collect import as_utc, parse_dt

ROOT       = Path(__file__).parent.parent
DATA_DIR   = ROOT / "artifacts" / "data"
OUT_PATH   = ROOT / "artifacts" / "labeling" / "items.json"

PER_SNAPSHOT_AND_SOURCE = 8   # 3 snapshots × 3 source types × 8 = 72 candidates for ~60 labels
MIN_CONTENT_CHARS       = 200
SEED                    = 42

BLOG_NAMES = {
    "blog_openai":      "OpenAI blog",
    "blog_huggingface": "Hugging Face blog",
    "blog_deepmind":    "Google DeepMind blog",
}

_AI_PATTERN = re.compile(
    r"\bAI\b|\bLLMs?\b|language models?|machine learning|deep learning|neural|"
    r"\bGPT|\bClaude\b|\bGemini\b|\bLlama\b|\bagents?\b|agentic|transformer|"
    r"diffusion|reinforcement learning|\bmodels?\b|inference|fine-tun|embedding",
    re.IGNORECASE,
)


def is_about_ai(title: str, content: str) -> bool:
    """Keyword screen; the labeler still skips anything off-topic that gets through."""
    return bool(_AI_PATTERN.search(title)) or len(_AI_PATTERN.findall(content[:1500])) >= 2


def item_key(item_id: str) -> str:
    """Short id safe for storage paths; item ids contain ':' and '/'."""
    return hashlib.sha1(item_id.encode()).hexdigest()[:12]


def snapshot_items(snapshot: dict) -> list[dict]:
    snapshot_id = snapshot["snapshot_id"]
    items = []
    for paper in snapshot["arxiv"]:
        items.append({
            "id":          f"arxiv:{paper['arxiv_id']}",
            "source_type": "arxiv",
            "source":      f"arXiv {paper['category']}",
            "title":       paper["title"],
            "date":        paper["published"][:10],
            "content":     paper["abstract"],
        })
    for post in snapshot["rss"]:
        items.append({
            "id":          f"blog:{post['url']}",
            "source_type": "blog",
            "source":      BLOG_NAMES.get(post["source"], post["source"]),
            "title":       post["title"],
            "date":        as_utc(parse_dt(post["published"])).date().isoformat(),
            "content":     post["summary"],
        })
    for post in snapshot["hn"]:
        items.append({
            "id":          f"hn:{post['hn_id']}",
            "source_type": "hackernews",
            "source":      "HackerNews",
            "title":       post["title"],
            "date":        post["published"][:10],
            "content":     post.get("summary", ""),
        })
    return [item | {"key": item_key(item["id"]), "snapshot_id": snapshot_id} for item in items]


def select(items: list[dict], per_group: int, rng: random.Random) -> list[dict]:
    """Same number of eligible items per (snapshot, source type), shuffled."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for item in items:
        if len(item["content"]) >= MIN_CONTENT_CHARS and is_about_ai(item["title"], item["content"]):
            groups.setdefault((item["snapshot_id"], item["source_type"]), []).append(item)

    selected = []
    for key in sorted(groups):
        pool = groups[key]
        selected.extend(rng.sample(pool, min(per_group, len(pool))))
    rng.shuffle(selected)
    return selected


def main() -> None:
    snapshots = [json.loads(p.read_text()) for p in sorted(DATA_DIR.glob("snapshot_*.json"))]
    if not snapshots:
        print(f"✗  No snapshots in {DATA_DIR}/ — run: uv run collect")
        return

    items    = [item for snap in snapshots for item in snapshot_items(snap)]
    selected = select(items, PER_SNAPSHOT_AND_SOURCE, random.Random(SEED))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(selected, indent=2, ensure_ascii=False))

    counts: dict[str, int] = {}
    for item in selected:
        key = f"{item['snapshot_id']} {item['source_type']}"
        counts[key] = counts.get(key, 0) + 1
    print(f"✓  {len(selected)} items → {OUT_PATH}")
    for key, count in sorted(counts.items()):
        flag = "" if count == PER_SNAPSHOT_AND_SOURCE else "  ⚠ fewer eligible items than target"
        print(f"   {key:<28} {count}{flag}")


if __name__ == "__main__":
    main()
