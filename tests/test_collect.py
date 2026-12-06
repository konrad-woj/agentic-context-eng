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
            return {"hits": [{"objectID": "1", "title": "LLM thing", "points": 99,
                              "num_comments": 5, "created_at": "2026-02-20T10:00:00Z"}]}

    monkeypatch.setattr(collect.requests, "get", lambda url, params, timeout: captured.append(params) or Resp())
    monkeypatch.setattr(collect.time, "sleep", lambda s: None)
    posts = collect.fetch_hackernews(collect.SNAPSHOTS[1], max_results=5)

    assert posts and posts[0]["points"] == 99
    assert all(p["tags"] == "story" and p["query"] for p in captured)
    assert all("created_at_i>=" in p["numericFilters"] for p in captured)
