"""Offline tests for collect.py (no network)."""

import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
pytest.importorskip("feedparser")

from steps import collect


@pytest.mark.parametrize("snap", collect.SNAPSHOTS, ids=lambda s: s["id"])
def test_hn_window_matches_snapshot_dates(snap):
    ts_from, ts_to = collect.hn_window(snap)
    start = datetime.fromtimestamp(ts_from, UTC).date().isoformat()
    end = datetime.fromtimestamp(ts_to, UTC).date().isoformat()
    assert start == snap["date_from"]
    assert end == snap["date_to"]


def test_hn_request_uses_valid_algolia_params(monkeypatch):
    captured = []

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"hits": [{"objectID": "1", "title": "LLM thing", "points": 99, "url": "https://example.com/a",
                              "num_comments": 5, "created_at": "2026-02-20T10:00:00Z"}]}

    monkeypatch.setattr(collect.requests, "get", lambda url, params, timeout: captured.append(params) or Resp())
    monkeypatch.setattr(collect, "fetch_article", lambda url: "Article body")
    monkeypatch.setattr(collect.time, "sleep", lambda s: None)
    posts = collect.fetch_hackernews(collect.SNAPSHOTS[1], max_results=5)

    assert posts and posts[0]["points"] == 99
    assert all(p["tags"] == "story" and p["query"] for p in captured)
    assert all("created_at_i>=" in p["numericFilters"] for p in captured)
    assert posts[0]["summary"] == "Article body"


def test_window_days_cover_the_whole_window():
    days = collect.window_days({"date_from": "2026-02-27", "date_to": "2026-03-02"})
    assert days == ["20260227", "20260228", "20260301", "20260302"]


def test_arxiv_queries_every_day_of_the_window(monkeypatch):
    queries = []
    empty_feed = '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
    monkeypatch.setattr(collect, "_arxiv_get", lambda params: queries.append(params["search_query"]) or empty_feed)
    monkeypatch.setattr(collect.time, "sleep", lambda s: None)
    snapshot = {"date_from": "2026-01-30", "date_to": "2026-01-31"}

    collect.fetch_arxiv(snapshot)

    assert len(queries) == 2 * len(collect.ARXIV_CATEGORIES)
    assert any("[202601300000 TO 202601302359]" in q for q in queries)


def test_arxiv_get_retries_rate_limits(monkeypatch):
    calls = []

    class Resp:
        def __init__(self, status: int):
            self.status_code, self.text = status, "<feed/>"

        def raise_for_status(self):
            if self.status_code >= 400:
                raise collect.requests.HTTPError(response=self)

    responses = iter([Resp(429), Resp(200)])
    monkeypatch.setattr(collect.requests, "get", lambda url, params, timeout: calls.append(1) or next(responses))
    monkeypatch.setattr(collect.time, "sleep", lambda s: None)

    assert collect._arxiv_get({}) == "<feed/>"
    assert len(calls) == 2


def test_article_text_drops_self_posts_and_empty_pages(monkeypatch):
    monkeypatch.setattr(collect, "fetch_article", lambda url: "" if "empty" in url else "text")
    monkeypatch.setattr(collect.time, "sleep", lambda s: None)
    posts = [
        {"url": "https://news.ycombinator.com/item?id=1"},
        {"url": "https://example.com/empty"},
        {"url": "https://example.com/ok"},
    ]

    kept = collect.attach_article_text(posts)

    assert [p["url"] for p in kept] == ["https://example.com/ok"]



class _Page:
    def __init__(self, status: int, text: str = ""):
        self.status_code, self.text, self.url = status, text, "https://example.com/post"
        self.content = text.encode()

    def raise_for_status(self):
        if self.status_code >= 400:
            raise collect.requests.HTTPError(response=self)


def test_fetch_article_returns_empty_on_http_error(monkeypatch):
    monkeypatch.setattr(collect.requests, "get", lambda url, timeout, headers: _Page(403))
    assert collect.fetch_article("https://example.com/post") == ""


def test_fetch_article_keeps_code_links_past_the_cap(monkeypatch):
    body = "word " * 2000 + "Code: https://github.com/acme/tool"
    monkeypatch.setattr(collect.requests, "get", lambda url, timeout, headers: _Page(200, "<html></html>"))
    monkeypatch.setattr(collect.trafilatura, "extract", lambda html, **kwargs: body)

    text = collect.fetch_article("https://example.com/post")

    assert text.endswith("Links: https://github.com/acme/tool")
    assert len(text) < collect.ARTICLE_MAX_CHARS + 100


def test_github_pages_map_to_raw_files():
    assert collect.github_raw_url("https://github.com/acme/tool") == "https://raw.githubusercontent.com/acme/tool/HEAD/README.md"
    assert collect.github_raw_url("https://github.com/acme/tool/blob/main/docs/AI.md") == "https://raw.githubusercontent.com/acme/tool/main/docs/AI.md"
    assert collect.github_raw_url("https://example.com/acme/tool") is None


def test_window_includes_its_last_day():
    assert collect.in_window("Sat, 31 Jan 2026 18:00:00 GMT", "2026-01-20", "2026-01-31")
    assert not collect.in_window("2026-02-01T00:00:00Z", "2026-01-20", "2026-01-31")


def test_rss_merges_archived_entries_and_refetches_their_text(monkeypatch):
    snapshot = {"id": "A_jan2026", "date_from": "2026-01-20", "date_to": "2026-01-31"}
    archived = {"url": "https://lab.example/old", "title": "Old", "published": "2026-01-25T10:00:00Z", "tags": []}
    live = {"url": "https://lab.example/new", "title": "New", "published": "Fri, 30 Jan 2026 10:00:00 GMT", "tags": []}
    monkeypatch.setattr(collect, "RSS_FEEDS", {"lab": "feed"})
    monkeypatch.setattr(collect, "feed_entries", lambda url: [live, archived])
    monkeypatch.setattr(collect, "archived_entries", lambda snapshot, source: [archived])
    monkeypatch.setattr(collect, "fetch_article", lambda url: f"text of {url}")
    monkeypatch.setattr(collect.time, "sleep", lambda seconds: None)

    posts = collect.fetch_rss(snapshot)

    assert [p["title"] for p in posts] == ["New", "Old"]
    assert posts[1]["summary"] == "text of https://lab.example/old"


def test_fetch_article_uses_the_charset_the_page_declares(monkeypatch):
    html = '<html><head><meta charset="utf-8"></head><body><article><p>' + "Proton’s “AI” offering. " * 20 + "</p></article></body></html>"
    page = _Page(200)
    page.content, page.text = html.encode("utf-8"), html.encode("utf-8").decode("latin-1")
    monkeypatch.setattr(collect.requests, "get", lambda url, timeout, headers: page)

    assert "Proton’s “AI” offering." in collect.fetch_article("https://example.com/post")
