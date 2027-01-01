"""Tests for the playbook's edits and time decay, the raw log, cards and reader profiles."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from lib import simulated_reader
from lib.digest_cards import parse_cards
from lib.playbook import Edits, Entry, Playbook, approx_tokens, render_feedback_log


def _entry(entry_id: str, helpful: int, harmful: int, last_confirmed_in: int) -> Entry:
    return Entry(id=entry_id, content=f"lesson {entry_id}", helpful=helpful, harmful=harmful,
                 created_in=0, last_confirmed_in=last_confirmed_in)


def test_edits_add_entries_and_count_one_vote_per_round():
    playbook = Playbook([]).apply(Edits(add=["Skip funding news", "skip  funding news", ""]), round_index=0)
    assert [(e.id, e.content, e.helpful) for e in playbook.entries] == [("e1", "Skip funding news", 1)]

    playbook = playbook.apply(Edits(helpful=["e1", "e1"], harmful=["e9"]), round_index=1)
    assert playbook.entries[0].helpful == 2
    assert playbook.entries[0].last_confirmed_in == 1


def test_a_harmful_vote_does_not_count_as_confirmation():
    playbook = Playbook([_entry("e1", 2, 0, last_confirmed_in=0)]).apply(Edits(harmful=["e1"]), round_index=1)
    assert playbook.entries[0].harmful == 1
    assert playbook.entries[0].last_confirmed_in == 0


def test_weight_halves_per_round_since_confirmation():
    entry = _entry("e1", helpful=4, harmful=0, last_confirmed_in=0)
    assert [entry.weight(r) for r in (0, 1, 2)] == [4.0, 2.0, 1.0]
    assert entry.weight(2, decay=False) == 4.0


def test_decay_lets_a_recent_lesson_overtake_an_old_one():
    old = _entry("old", helpful=3, harmful=0, last_confirmed_in=0)
    recent = _entry("new", helpful=2, harmful=0, last_confirmed_in=1)
    playbook = Playbook([old, recent])
    assert [e.id for e in playbook.ranked(round_index=2)] == ["new", "old"]
    assert [e.id for e in playbook.ranked(round_index=2, decay=False)] == ["old", "new"]


def test_entries_with_net_harm_are_dropped():
    playbook = Playbook([_entry("e1", 1, 1, 0), _entry("e2", 1, 2, 0), _entry("e3", 1, 0, 0)])
    assert [e.id for e in playbook.ranked(round_index=0)] == ["e3"]


def test_render_stops_at_the_budget():
    playbook = Playbook([_entry(f"e{n}", helpful=10 - n, harmful=0, last_confirmed_in=0) for n in range(8)])
    text = playbook.render(round_index=0, budget_tokens=10)
    assert approx_tokens(text) <= 10
    assert text.splitlines()[0] == "- lesson e0"


def test_playbook_round_trips_through_json():
    playbook = Playbook([_entry("e1", 2, 1, 1)])
    assert Playbook.from_json(playbook.to_json()) == playbook


def test_feedback_log_is_newest_round_first_and_within_budget():
    older = [{"title": "Old card", "rating": 2, "reason": "too vague"}]
    newer = [{"title": f"New card {n}", "rating": 5, "reason": "has code"} for n in range(50)]
    text = render_feedback_log([older, newer], budget_tokens=60)
    assert text.startswith("- rated 5/5: New card 0")
    assert "Old card" not in text
    assert approx_tokens(text) <= 60


def test_parse_cards_keeps_known_items_once():
    pool = [{"key": "aaaaaaaaaaaa"}, {"key": "bbbbbbbbbbbb"}]
    text = (
        "---CARD---\nITEM: aaaaaaaaaaaa\nTITLE: First\nWHAT: x\nMATURITY: research\n"
        "RESULTS: none\nCODE: none\nWHY: y\n---END---\n"
        "---CARD---\nITEM: aaaaaaaaaaaa\nTITLE: Duplicate\n---END---\n"
        "---CARD---\n**ITEM:** `zzzzzzzzzzzz`\nTITLE: Not in pool\n---END---\n"
        "---CARD---\n**ITEM:** `bbbbbbbbbbbb`\nTITLE: Second\n---END---"
    )
    cards = parse_cards(text, pool)
    assert [(c.item, c.title) for c in cards] == [("aaaaaaaaaaaa", "First"), ("bbbbbbbbbbbb", "Second")]
    assert "ITEM" not in cards[0].to_text()


def test_reader_profile_adds_the_change_only_from_march(tmp_path, monkeypatch):
    (tmp_path / "alex_profile.md").write_text(
        "# Alex\n\n## Taste\nWants code.\n\n## From March 2026\nNow wants open weights."
    )
    monkeypatch.setattr(simulated_reader, "PERSONAS_DIR", tmp_path)
    assert simulated_reader.reader_profile("alex", "B_feb2026") == "Wants code."
    assert simulated_reader.reader_profile("alex", "C_mar2026").endswith("Now wants open weights.")

    (tmp_path / "alex_profile.md").write_text("Wants code.")
    with pytest.raises(ValueError, match="sections"):
        simulated_reader.reader_profile("alex", "B_feb2026")
