"""
Run one round of the personalization study (PLAN.md, Phase 5).

A round is one snapshot. For each reader it:
  1. writes the digests: every arm of the round, 3 runs each, from the same item pool;
  2. has the simulated reader rate every card (blind: card text only);
  3. updates the ACE playbook from all of the round's ratings (Reflector + Curator).

Arms get their added context from earlier rounds only:
  static        nothing
  note          personas/<reader>_note.md
  log           rated cards of earlier rounds, newest first, cut to the budget
  ace           the playbook after the previous round, with time decay
  ace_no_decay  the same playbook without decay (round C, only if it differs)

Every stage skips work whose output already exists, so a failed run resumes.

Usage:
  uv run study-round A      # then B, then C

Output (artifacts/study/):
  pools/<snapshot>.json                      items every arm chooses from
  digests/<round>/<reader>/<arm>_run<n>.json cards + the added context used
  ratings/<round>/<reader>.json              card id → rating and reason
  playbooks/<reader>_after_<round>.json      playbook state after the round
  playbooks/<reader>_<round>_reflection.json the Reflector's and Curator's output
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from lib.digest_cards import Card, digest_messages, parse_cards, study_pool
from lib.llm import WRITER, complete
from lib.playbook import Playbook, approx_tokens, curate, reflect, render_feedback_log
from lib.simulated_reader import PERSONAS_DIR, rate_card, reader_profile

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "artifacts" / "data"
STUDY_DIR = ROOT / "artifacts" / "study"

ROUNDS = {"A": "A_jan2026", "B": "B_feb2026", "C": "C_mar2026"}
PERSONAS = ("alex", "jordan")
RUNS_PER_ARM = 3
BUDGET_TOKENS = 500
DIGEST_TEMPERATURE = 0.7
RATING_WORKERS = 8


def _round_index(round_name: str) -> int:
    return list(ROUNDS).index(round_name)


def _read_json(path: Path):
    return json.loads(path.read_text())


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


# ── Added context per arm ─────────────────────────────────────────────────────


def _playbook_after(persona: str, round_name: str) -> Playbook:
    path = STUDY_DIR / "playbooks" / f"{persona}_after_{round_name}.json"
    return Playbook.from_json(path.read_text()) if path.exists() else Playbook([])


def rated_cards(persona: str, round_name: str) -> list[dict]:
    """Every rated card of a round for one reader, in a seeded shuffled order."""
    ratings = _read_json(STUDY_DIR / "ratings" / round_name / f"{persona}.json")
    cards = []
    for path in sorted((STUDY_DIR / "digests" / round_name / persona).glob("*.json")):
        digest = _read_json(path)
        for card in digest["cards"]:
            card_id = f"{digest['arm']}_run{digest['run']}_{card['item']}"
            rating = ratings[card_id]
            cards.append({
                "card_id": card_id, "title": card["title"], "card_text": Card(**card).to_text(),
                "rating": rating["rating"], "reason": rating["reason"],
            })
    random.Random(f"{persona}-{round_name}").shuffle(cards)
    return cards


def added_contexts(persona: str, round_name: str) -> dict[str, str]:
    """Arm name → the context it adds to the prompt this round."""
    index = _round_index(round_name)
    if index == 0:
        return {"static": ""}
    earlier_rounds = list(ROUNDS)[:index]
    previous_playbook = _playbook_after(persona, earlier_rounds[-1])
    contexts = {
        "static": "",
        "note": (PERSONAS_DIR / f"{persona}_note.md").read_text().strip(),
        "log": render_feedback_log([rated_cards(persona, r) for r in earlier_rounds], BUDGET_TOKENS),
        "ace": previous_playbook.render(index, BUDGET_TOKENS, decay=True),
    }
    no_decay = previous_playbook.render(index, BUDGET_TOKENS, decay=False)
    if no_decay != contexts["ace"]:
        contexts["ace_no_decay"] = no_decay
    for arm, context in contexts.items():
        if approx_tokens(context) > BUDGET_TOKENS:
            raise ValueError(f"{persona} {arm}: {approx_tokens(context)} tokens, over the {BUDGET_TOKENS} budget")
    return contexts


# ── Stages ────────────────────────────────────────────────────────────────────


def write_digests(round_name: str, pool: list[dict]) -> None:
    for persona in PERSONAS:
        for arm, context in added_contexts(persona, round_name).items():
            for run in range(1, RUNS_PER_ARM + 1):
                path = STUDY_DIR / "digests" / round_name / persona / f"{arm}_run{run}.json"
                if path.exists():
                    continue
                reply = complete(WRITER, digest_messages(persona, pool, context), temperature=DIGEST_TEMPERATURE)
                cards = parse_cards(reply.text, pool)
                _write_json(path, {
                    "round": round_name, "persona": persona, "arm": arm, "run": run,
                    "added_context": context, "cards": [card.to_dict() for card in cards],
                    "raw_output": reply.text,
                    "usage": {"prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens},
                })
                print(f"  ✓ {persona} {arm} run {run}: {len(cards)} cards, {reply.total_tokens} tokens")


def rate_digests(round_name: str) -> None:
    for persona in PERSONAS:
        profile = reader_profile(persona, ROUNDS[round_name])
        path = STUDY_DIR / "ratings" / round_name / f"{persona}.json"
        ratings = _read_json(path) if path.exists() else {}
        pending = []
        for digest_path in sorted((STUDY_DIR / "digests" / round_name / persona).glob("*.json")):
            digest = _read_json(digest_path)
            for card in digest["cards"]:
                card_id = f"{digest['arm']}_run{digest['run']}_{card['item']}"
                if card_id not in ratings:
                    pending.append((card_id, Card(**card).to_text()))

        with ThreadPoolExecutor(RATING_WORKERS) as pool:
            results = pool.map(lambda job: (job[0], rate_card(profile, job[1])), pending)
            for card_id, rating in results:
                ratings[card_id] = {"rating": rating.score, "reason": rating.reason}
        _write_json(path, ratings)
        print(f"  ✓ {persona}: {len(pending)} cards rated, {len(ratings)} in total")


def update_playbooks(round_name: str) -> None:
    index = _round_index(round_name)
    for persona in PERSONAS:
        path = STUDY_DIR / "playbooks" / f"{persona}_after_{round_name}.json"
        if path.exists():
            continue
        playbook = _playbook_after(persona, list(ROUNDS)[index - 1]) if index else Playbook([])
        reflection, reflect_tokens = reflect(persona, rated_cards(persona, round_name), playbook)
        edits, curate_tokens = curate(persona, reflection, playbook)
        updated = playbook.apply(edits, index)
        _write_json(STUDY_DIR / "playbooks" / f"{persona}_{round_name}_reflection.json", {
            "reflection": reflection, "edits": asdict(edits),
            "tokens": {"reflector": reflect_tokens, "curator": curate_tokens},
        })
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(updated.to_json())
        print(f"  ✓ {persona}: {len(edits.add)} added, {len(edits.helpful)} helpful, "
              f"{len(edits.harmful)} harmful → {len(updated.entries)} entries")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("round", choices=list(ROUNDS))
    round_name = parser.parse_args().round
    snapshot_id = ROUNDS[round_name]

    pool_path = STUDY_DIR / "pools" / f"{snapshot_id}.json"
    if not pool_path.exists():
        _write_json(pool_path, study_pool(_read_json(DATA_DIR / f"snapshot_{snapshot_id}.json")))
    pool = _read_json(pool_path)

    print(f"\nRound {round_name} ({snapshot_id}), {len(pool)} items in the pool")
    print("Writing digests...")
    write_digests(round_name, pool)
    print("Rating cards (simulated reader)...")
    rate_digests(round_name)
    if round_name != list(ROUNDS)[-1]:
        print("Updating playbooks...")
        update_playbooks(round_name)
    print(f"Done. Next: {'uv run study-report' if round_name == 'C' else 'the next round'}")


if __name__ == "__main__":
    main()
