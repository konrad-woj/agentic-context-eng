"""
Check that labeling items still match their original sources.

Re-fetches a seeded random sample of items from where they came from (arXiv
API by id, article pages via the reader) and compares the text we store with
what the source serves now. Low similarity means the stored text drifted or
was altered; it is reported, never fixed silently.

Usage:
  uv run python scripts/check_item_sources.py [--sample 12]

Example output line:
  0.998  arxiv  arxiv:2602.00846v2  Omni-RRM: Advancing Omni Reward Modeling…
"""

import argparse
import difflib
import json
import random
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from steps.collect import clamp, fetch_article  # noqa: E402

ITEMS_PATH = ROOT / "artifacts" / "labeling" / "items.json"
DATA_DIR   = ROOT / "artifacts" / "data"
DRIFT_THRESHOLD = 0.9


def similarity(stored: str, current: str) -> float:
    return difflib.SequenceMatcher(None, " ".join(stored.split()), " ".join(current.split())).ratio()


def current_arxiv_abstract(arxiv_id: str) -> str:
    resp = requests.get("https://export.arxiv.org/api/query", params={"id_list": arxiv_id}, timeout=30)
    resp.raise_for_status()
    summary = ET.fromstring(resp.text).find("{http://www.w3.org/2005/Atom}entry/{http://www.w3.org/2005/Atom}summary")
    return summary.text.strip().replace("\n", " ") if summary is not None and summary.text else ""


def source_urls() -> dict[str, str]:
    """Item id → article URL, from the collected snapshots."""
    urls = {}
    for path in DATA_DIR.glob("snapshot_*.json"):
        snapshot = json.loads(path.read_text())
        urls.update({f"blog:{post['url']}": post["url"] for post in snapshot["rss"]})
        urls.update({f"hn:{post['hn_id']}": post["url"] for post in snapshot["hn"]})
    return urls


def current_text(item: dict, urls: dict[str, str]) -> str:
    if item["source_type"] == "arxiv":
        return current_arxiv_abstract(item["id"].removeprefix("arxiv:"))
    return clamp(fetch_article(urls[item["id"]]), 3000)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sample", type=int, default=12)
    args = parser.parse_args()

    items = json.loads(ITEMS_PATH.read_text())
    urls  = source_urls()
    sample = random.Random(7).sample(items, min(args.sample, len(items)))

    drifted = 0
    for item in sample:
        try:
            score = similarity(item["content"], current_text(item, urls))
        except requests.RequestException as error:
            print(f"  ?    {item['source_type']:<10} {item['id'][:40]:<40} fetch failed: {error}")
            continue
        drifted += score < DRIFT_THRESHOLD
        flag = "  ⚠ drift" if score < DRIFT_THRESHOLD else ""
        print(f"{score:.3f}  {item['source_type']:<10} {item['id'][:40]:<40} {item['title'][:50]}{flag}")
        time.sleep(3)

    print(f"\n{drifted} of {len(sample)} sampled items below {DRIFT_THRESHOLD} similarity")


if __name__ == "__main__":
    main()
