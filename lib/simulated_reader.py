"""The simulated reader: an OpenAI model that rates digest cards from a private taste profile.

Each profile lives in personas/<persona>_profile.md with two sections:

    ## Taste
    ...what the reader wants, does not want, and what earns a 5 or a 1...

    ## From March 2026
    ...one change of taste...

Snapshots before March see only "Taste"; snapshot C sees both. The digest
writer never reads these files.

Example:
    profile = reader_profile("alex", snapshot_id="C_mar2026")
    rating = rate_card(profile, card.to_text())     # Rating(score=4, reason="...")
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from lib.llm import READER, complete

PERSONAS_DIR = Path(__file__).parent.parent / "personas"
TASTE_HEADING = "## Taste"
CHANGE_HEADING = "## From March 2026"
SNAPSHOTS_WITH_CHANGE = {"C_mar2026"}


@dataclass(frozen=True)
class Rating:
    score: int
    reason: str


def reader_profile(persona: str, snapshot_id: str) -> str:
    """The part of the profile in force for the snapshot."""
    text = (PERSONAS_DIR / f"{persona}_profile.md").read_text()
    if TASTE_HEADING not in text or CHANGE_HEADING not in text:
        raise ValueError(f"{persona}_profile.md needs the sections '{TASTE_HEADING}' and '{CHANGE_HEADING}'")
    taste, _, change = text.partition(CHANGE_HEADING)
    taste = taste.split(TASTE_HEADING, 1)[1].strip()
    if snapshot_id in SNAPSHOTS_WITH_CHANGE:
        return f"{taste}\n\nSince March 2026:\n{change.strip()}"
    return taste


def rate_card(profile: str, card_text: str) -> Rating:
    prompt = (
        "You are the reader described below. Rate how useful this card from your AI news digest "
        "is to you, from 1 (useless) to 5 (excellent), judging only by your own taste.\n\n"
        f"Who you are and what you want:\n{profile}\n\n"
        f"The card:\n{card_text}\n\n"
        'Return JSON: {"rating": <1-5>, "reason": "<one sentence, in your voice>"}'
    )
    reply = complete(READER, [{"role": "user", "content": prompt}], json_output=True).json()
    score = int(reply["rating"])
    if not 1 <= score <= 5:
        raise ValueError(f"rating out of range: {score}")
    return Rating(score=score, reason=str(reply["reason"]).strip())
