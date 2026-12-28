"""
AI Digest Data Collector
========================
Collects arXiv papers, HackerNews stories and lab blog posts for three date
windows ("snapshots"):

  A: Jan 20–31 2026
  B: Feb 15–28 2026
  C: Mar  1–15 2026

arXiv is queried one day at a time so every day of a window is represented.
HackerNews stories carry the linked article's text; link-only stories and
self-posts are dropped. Blog posts carry the article text. Article text is
fetched directly and extracted with trafilatura, capped at 3000 characters.

All snapshots are fetched in one run, after the fact, so they describe each
window as the sources show it today; they are not live captures.

Usage:
  uv run collect

Output:
  artifacts/data/snapshot_A_jan2026.json
  artifacts/data/snapshot_B_feb2026.json
  artifacts/data/snapshot_C_mar2026.json
"""

import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

import feedparser
import requests
import trafilatura

ROOT = Path(__file__).parent.parent

# ── Snapshot configuration ────────────────────────────────────────────────────

SNAPSHOTS = [
    {
        "id":            "A_jan2026",
        "label":         "Jan 20–31 2026",
        "date_from":     "2026-01-20",
        "date_to":       "2026-01-31",
        "jordan_keywords": ["mcp", "linux foundation", "microsoft", "anthropic", "revenue", "governance", "enterprise"],
        "alex_keywords":   ["protocol", "sdk", "open source", "benchmark", "architecture", "inference"],
    },
    {
        "id":            "B_feb2026",
        "label":         "Feb 15–28 2026",
        "date_from":     "2026-02-15",
        "date_to":       "2026-02-28",
        "jordan_keywords": ["enterprise", "coding", "vendor", "adoption", "safety", "report", "revenue"],
        "alex_keywords":   ["swe-bench", "context window", "token", "computer use", "benchmark", "api", "sonnet"],
    },
    {
        "id":            "C_mar2026",
        "label":         "Mar 1–15 2026",
        "date_from":     "2026-03-01",
        "date_to":       "2026-03-15",
        "jordan_keywords": ["gpt-5.4", "human baseline", "agent", "workforce", "standard", "install"],
        "alex_keywords":   ["osworld", "alphaevolve", "compute", "evolutionary", "coding agent", "mcp sdk"],
    },
]

# ── RSS feeds ─────────────────────────────────────────────────────────────────

RSS_FEEDS = {
    "anthropic":   "https://www.anthropic.com/news/rss.xml",
    "openai":      "https://openai.com/blog/rss.xml",
    "deepmind":    "https://deepmind.google/blog/rss.xml",
    "huggingface": "https://huggingface.co/blog/feed.xml",
    "langchain":   "https://blog.langchain.dev/rss/",
    "mistral":     "https://mistral.ai/news/rss.xml",
}

ARXIV_CATEGORIES = ["cs.AI", "cs.LG", "cs.CL"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def clamp(text: str, max_chars: int = 600) -> str:
    return text[:max_chars] + "..." if len(text) > max_chars else text


ARTICLE_MAX_CHARS = 3000
_CODE_LINK_RE = re.compile(r"https?://(?:github\.com|huggingface\.co)/[\w\-.]+/[\w\-.]+")


def fetch_article(url: str, timeout: int = 20) -> str:
    """Fetch a page and return its main text, capped, with code links kept.

    The text is the page's article body as extracted by trafilatura (Markdown,
    links inline). GitHub / Hugging Face links found anywhere in it are listed
    after the cap, so a link near the end of a long post is not lost.
    Returns "" when the page can't be fetched or has no extractable text.

    Example:
        fetch_article("https://openai.com/index/taisei/")
        # "# Taisei Corporation shapes the next generation of talent with AI\n\n..."
    """
    try:
        resp = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
    except requests.RequestException as error:
        status = getattr(error.response, "status_code", None)
        print(f"      ✗ fetch {status or type(error).__name__}: {url[:70]}")
        return ""

    text = trafilatura.extract(resp.text, output_format="markdown", include_links=True, url=resp.url) or ""
    if not text:
        return ""

    code_links = list(dict.fromkeys(_CODE_LINK_RE.findall(text)))[:10]
    body = clamp(text, ARTICLE_MAX_CHARS)
    return body + ("\n\nLinks: " + "  ".join(code_links) if code_links else "")


def strip_html(text: str) -> str:
    """Strip HTML tags from text."""
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_dt(date_str: str) -> datetime | None:
    """Parse a datetime string into a datetime object."""
    if not date_str:
        return None
    formats = [
        "%a, %d %b %Y %H:%M:%S %z",
        "%a, %d %b %Y %H:%M:%S GMT",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S.%f%z",
    ]
    for fmt in formats:
        try:
            dt = datetime.strptime(date_str.strip(), fmt)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            continue
    return None


def in_window(date_str: str, date_from: str, date_to: str) -> bool:
    """Check if a date string falls within the specified date range."""
    dt = parse_dt(date_str)
    if not dt:
        return False
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    d_from = datetime.strptime(date_from, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    d_to   = datetime.strptime(date_to,   "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return d_from <= dt <= d_to


def score_relevance(
    items: list[dict],
    alex_keywords: list[str],
    jordan_keywords: list[str],
) -> None:
    """Adds alex_score and jordan_score to each item: keyword hit count per persona.
    Used by generate_digests.py to rank items before generation.
    """
    for item in items:
        haystack = (
            item.get("title", "") + " " +
            item.get("abstract", item.get("summary", ""))
        ).lower()
        item["alex_score"]   = sum(1 for kw in alex_keywords   if kw in haystack)
        item["jordan_score"] = sum(1 for kw in jordan_keywords if kw in haystack)


# ── Source 1: arXiv ───────────────────────────────────────────────────────────

ARXIV_RETRY_DELAYS = (10, 30, 60)   # seconds; arXiv answers bursts with 429


def window_days(snapshot: dict) -> list[str]:
    """Every day of the snapshot window as YYYYMMDD, inclusive."""
    start = datetime.strptime(snapshot["date_from"], "%Y-%m-%d")
    end   = datetime.strptime(snapshot["date_to"], "%Y-%m-%d")
    return [(start + timedelta(days=offset)).strftime("%Y%m%d")
            for offset in range((end - start).days + 1)]


def _arxiv_get(params: dict) -> str | None:
    """Query the arXiv API, retrying rate-limit and server errors with backoff."""
    for delay in (*ARXIV_RETRY_DELAYS, None):
        try:
            resp = requests.get("https://export.arxiv.org/api/query", params=params, timeout=30)
            resp.raise_for_status()
            return resp.text
        except requests.RequestException as e:
            status = getattr(e.response, "status_code", None)
            if delay is None or (status is not None and status not in (429, 500, 502, 503)):
                print(f"      ✗ {e}")
                return None
            print(f"      … arXiv {status or 'error'}, retrying in {delay}s")
            time.sleep(delay)
    return None


def _parse_arxiv_feed(xml_text: str, cat: str) -> list[dict]:
    ns   = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_text)
    papers = []

    for entry in root.findall("a:entry", ns):

        def txt(tag: str) -> str:
            el = entry.find(tag, ns)
            return el.text.strip() if el is not None and el.text else ""

        raw_id   = txt("a:id")
        arxiv_id = raw_id.split("/abs/")[-1].strip()
        abstract = txt("a:summary").replace("\n", " ")

        url = raw_id
        for link in entry.findall("a:link", ns):
            if link.get("type") == "text/html":
                url = link.get("href", raw_id)
                break

        # GitHub link sometimes appears in abstract (e.g. via Papers with Code)
        gh = re.search(r"https?://github\.com/[\w\-]+/[\w\-]+", abstract)

        authors = [
            a.find("a:name", ns).text
            for a in entry.findall("a:author", ns)
            if a.find("a:name", ns) is not None
        ]

        papers.append({
            "source":     "arxiv",
            "category":   cat,
            "arxiv_id":   arxiv_id,
            "url":        url,
            "github_url": gh.group(0) if gh else "",
            "title":      txt("a:title").replace("\n", " "),
            "abstract":   abstract,
            "authors":    authors[:5],
            "published":  txt("a:published"),
        })
    return papers


def fetch_arxiv(snapshot: dict, max_per_cat_per_day: int = 3) -> list[dict]:
    """Fetches papers per category for every day of the window.

    One query per day: a single window-wide query sorted by date returns only
    the window's last day.
    """
    papers = []

    for cat in ARXIV_CATEGORIES:
        print(f"    arXiv [{cat}] ...")
        for day in window_days(snapshot):
            params = {
                "search_query": f"cat:{cat} AND submittedDate:[{day}0000 TO {day}2359]",
                "sortBy":       "submittedDate",
                "sortOrder":    "descending",
                "max_results":  max_per_cat_per_day,
            }
            xml_text = _arxiv_get(params)
            if xml_text:
                papers.extend(_parse_arxiv_feed(xml_text, cat))
            time.sleep(3)   # arXiv rate limit

    seen, unique = set(), []
    for p in papers:
        if p["arxiv_id"] not in seen:
            seen.add(p["arxiv_id"])
            unique.append(p)

    print(f"    → {len(unique)} papers")
    return unique


# ── Source 2: HackerNews ──────────────────────────────────────────────────────

# HN Algolia: `tags` only accepts item types (story, comment, show_hn, …), not
# topics — the old tags "ai"/"machine-learning" always returned 0 hits. Topic
# filtering goes through `query`; each query is a separate relevance search.
HN_QUERIES   = ["LLM", "AI", "GPT", "Claude", "Gemini", "AI agent"]
HN_MIN_POINTS = 30


def hn_window(snapshot: dict) -> tuple[int, int]:
    """Unix timestamps for the snapshot window, derived from its dates (inclusive, UTC)."""
    start = datetime.strptime(snapshot["date_from"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end   = datetime.strptime(snapshot["date_to"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(start.timestamp()), int(end.timestamp()) + 86399


def fetch_hackernews(snapshot: dict, max_results: int = 30) -> list[dict]:
    """Fetches top AI-related HN stories posted within the snapshot window."""
    ts_from, ts_to = hn_window(snapshot)
    posts = []

    for query in HN_QUERIES:
        print(f"    HackerNews [{query}] ...")
        params = {
            "query":          query,
            "tags":           "story",
            "numericFilters": (
                f"created_at_i>={ts_from},"
                f"created_at_i<={ts_to},"
                f"points>{HN_MIN_POINTS}"
            ),
            "hitsPerPage":    max_results,
            "attributesToRetrieve": "title,url,points,num_comments,created_at,objectID,author",
        }
        try:
            resp = requests.get(
                "https://hn.algolia.com/api/v1/search",
                params=params,
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, json.JSONDecodeError) as e:
            print(f"      ✗ {e}")
            continue

        for hit in data.get("hits", []):
            hn_id = hit.get("objectID", "")
            posts.append({
                "source":       "hackernews",
                "hn_id":        hn_id,
                "query":        query,
                "url":          hit.get("url") or f"https://news.ycombinator.com/item?id={hn_id}",
                "title":        hit.get("title") or "",
                "points":       hit.get("points") or 0,
                "num_comments": hit.get("num_comments") or 0,
                "author":       hit.get("author", ""),
                "published":    hit.get("created_at", ""),
            })

        time.sleep(1)

    seen, unique = set(), []
    for p in sorted(posts, key=lambda x: x["points"], reverse=True):
        key = p["hn_id"] or p["title"].lower()[:50]
        if key not in seen:
            seen.add(key)
            unique.append(p)

    if not unique:
        print("    ⚠ HackerNews returned 0 posts — check the API response before continuing")
    with_text = attach_article_text(unique[:max_results])
    print(f"    → {len(unique)} posts, {len(with_text)} of the top {max_results} with article text")
    return with_text


def attach_article_text(posts: list[dict]) -> list[dict]:
    """Adds the linked article's text as `summary`; drops posts without one.

    Title and points alone left every HN label a guess. Ask HN and other
    self-posts link back to news.ycombinator.com and are dropped too.
    """
    kept = []
    for post in posts:
        if "news.ycombinator.com" in post["url"]:
            continue
        text = fetch_article(post["url"])
        time.sleep(1)
        if text:
            kept.append(post | {"summary": text})
    return kept


# ── Source 3: RSS ─────────────────────────────────────────────────────────────

def fetch_rss(snapshot: dict, max_per_feed: int = 8) -> list[dict]:
    """For snapshots within the last 3 months RSS is complete. feedparser handles all major formats (RSS 2.0, Atom)."""
    posts = []

    for source, feed_url in RSS_FEEDS.items():
        print(f"    RSS [{source}] ...")
        try:
            feed = feedparser.parse(feed_url)
        except Exception as e:
            print(f"      ✗ {e}")
            continue

        count = 0
        for entry in feed.entries:
            pub = entry.get("published", entry.get("updated", ""))
            if not in_window(pub, snapshot["date_from"], snapshot["date_to"]):
                continue

            url = entry.get("link", "")
            content = fetch_article(url) if url else ""

            if not content:
                print(f"      ✗ empty content — skipping {entry.get('title', '')[:50]}")
                continue

            posts.append({
                "source":    f"blog_{source}",
                "url":       url,
                "title":     entry.get("title", "").strip(),
                "summary":   content,
                "published": pub,
                "tags":      [t.get("term", "") for t in entry.get("tags", [])],
            })

            count += 1
            if count >= max_per_feed:
                break

            time.sleep(1)

        time.sleep(0.5)

    print(f"    → {len(posts)} RSS posts")
    return posts


# ── Collect ───────────────────────────────────────────────────────────────────

def collect(snapshot: dict) -> dict:
    """Collects data from all sources for a given snapshot configuration."""
    print(f"\n{'═' * 62}")
    print(f"  Snapshot {snapshot['id']}: {snapshot['label']}")
    print(f"  Window: {snapshot['date_from']} → {snapshot['date_to']}")
    print(f"{'═' * 62}")

    arxiv = fetch_arxiv(snapshot)
    hn    = fetch_hackernews(snapshot)
    rss   = fetch_rss(snapshot)

    # Score relevance per persona — generate_digests.py uses these to rank items
    for items in [arxiv, hn, rss]:
        score_relevance(items, snapshot["alex_keywords"], snapshot["jordan_keywords"])

    return {
        "snapshot_id":  snapshot["id"],
        "label":        snapshot["label"],
        "date_from":    snapshot["date_from"],
        "date_to":      snapshot["date_to"],
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "persona_keywords": {
            "alex":   snapshot["alex_keywords"],
            "jordan": snapshot["jordan_keywords"],
        },
        "counts": {
            "arxiv": len(arxiv),
            "hn":    len(hn),
            "rss":   len(rss),
        },
        "arxiv": arxiv,
        "hn":    hn,
        "rss":   rss,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    out_dir = ROOT / "artifacts" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("AI Digest Collector")
    print(f"Snapshots: {len(SNAPSHOTS)}")
    print(f"Sources: arXiv ({len(ARXIV_CATEGORIES)} categories) + HackerNews + RSS ({len(RSS_FEEDS)} feeds)")

    for snapshot in SNAPSHOTS:
        out_path = out_dir / f"snapshot_{snapshot['id']}.json"

        if out_path.exists():
            print(f"\n  {snapshot['id']} already exists — skipping")
            print(f"  Delete {out_path} to re-collect.")
            continue

        data = collect(snapshot)

        out_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False)
        )

        total = sum(data["counts"].values())
        print(f"\n✓  {out_path.name}")
        print(f"   arXiv {data['counts']['arxiv']} | "
              f"HN {data['counts']['hn']} | "
              f"RSS {data['counts']['rss']} | "
              f"Total {total}")

        time.sleep(2)

    print("\n\n✅ All snapshots collected → ./data/")
    print("Next step: uv run gen-trainset")


if __name__ == "__main__":
    main()
