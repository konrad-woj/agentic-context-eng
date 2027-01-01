"""ACE-style playbook: entries with helpful/harmful counters, changed only by small edits.

An LLM Reflector reads a round's rated cards and names lessons, marking which
existing entries the ratings support or contradict. An LLM Curator turns the
lessons into edits: add a new entry, or count a vote on an existing one. The
playbook is never rewritten as a whole.

Time decay is this project's addition to ACE: an entry's weight halves for
every snapshot since a rating last confirmed it.

Example:
    playbook = Playbook(entries=[])
    reflection, _ = reflect("alex", rated_cards, playbook)
    edits, _ = curate("alex", reflection, playbook)
    playbook = playbook.apply(edits, round_index=0)
    playbook.render(round_index=1, budget_tokens=500)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace

from lib.digest_cards import READER_ROLES
from lib.llm import WRITER, complete

HALF_LIFE_ROUNDS = 1


def approx_tokens(text: str) -> int:
    """About four characters per token; the same count is used for every arm's budget."""
    return len(text) // 4


@dataclass(frozen=True)
class Entry:
    id: str
    content: str
    helpful: int
    harmful: int
    created_in: int
    last_confirmed_in: int

    def weight(self, round_index: int, decay: bool = True) -> float:
        net = self.helpful - self.harmful
        if not decay:
            return float(net)
        age = round_index - self.last_confirmed_in
        return net * 0.5 ** (age / HALF_LIFE_ROUNDS)


@dataclass(frozen=True)
class Edits:
    add: list[str] = field(default_factory=list)
    helpful: list[str] = field(default_factory=list)
    harmful: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Playbook:
    entries: list[Entry]

    def apply(self, edits: Edits, round_index: int) -> Playbook:
        """One vote per listed entry per round; new entries start at one helpful vote; unknown ids are ignored."""
        entries = []
        for entry in self.entries:
            helpful = entry.helpful + (entry.id in edits.helpful)
            harmful = entry.harmful + (entry.id in edits.harmful)
            confirmed = round_index if helpful > entry.helpful else entry.last_confirmed_in
            entries.append(replace(entry, helpful=helpful, harmful=harmful, last_confirmed_in=confirmed))

        known = {_normalize(entry.content) for entry in entries}
        for content in edits.add:
            if _normalize(content) in known or not content.strip():
                continue
            known.add(_normalize(content))
            entries.append(Entry(
                id=f"e{len(entries) + 1}", content=content.strip(), helpful=1, harmful=0,
                created_in=round_index, last_confirmed_in=round_index,
            ))
        return Playbook(entries)

    def ranked(self, round_index: int, decay: bool = True) -> list[Entry]:
        """Entries with positive weight, heaviest first; ties keep the oldest first."""
        kept = [entry for entry in self.entries if entry.weight(round_index, decay) > 0]
        return sorted(kept, key=lambda entry: -entry.weight(round_index, decay))

    def render(self, round_index: int, budget_tokens: int, decay: bool = True) -> str:
        """Bullet list of the heaviest entries that fit the token budget."""
        lines: list[str] = []
        for entry in self.ranked(round_index, decay):
            line = f"- {entry.content}"
            if approx_tokens("\n".join([*lines, line])) > budget_tokens:
                break
            lines.append(line)
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps([asdict(entry) for entry in self.entries], indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> Playbook:
        return cls([Entry(**entry) for entry in json.loads(text)])


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _entries_text(playbook: Playbook) -> str:
    return "\n".join(f"{e.id}: {e.content}" for e in playbook.entries) or "(empty)"


def _rated_cards_text(rated_cards: list[dict]) -> str:
    return "\n\n".join(
        f"Card {n}: rated {card['rating']}/5. Reader's reason: {card['reason']}\n{card['card_text']}"
        for n, card in enumerate(rated_cards, 1)
    )


def reflect(persona: str, rated_cards: list[dict], playbook: Playbook) -> tuple[dict, int]:
    """Reflector: lessons about the reader's taste, and which entries the ratings support or contradict.

    `rated_cards` items have keys card_text, rating and reason.
    Returns ({"lessons": [str], "supported": [entry id], "contradicted": [entry id]}, tokens used).
    """
    prompt = (
        f"You study how {READER_ROLES[persona]} rates the cards of an AI news digest (1 = useless, "
        "5 = excellent), to learn what this reader wants.\n\n"
        f"Current playbook entries:\n{_entries_text(playbook)}\n\n"
        f"This round's rated cards:\n\n{_rated_cards_text(rated_cards)}\n\n"
        "Return JSON with three keys:\n"
        '- "lessons": up to 8 short, specific statements about what this reader wants or does not '
        "want in a digest, each backed by several ratings above.\n"
        '- "supported": ids of playbook entries these ratings confirm.\n'
        '- "contradicted": ids of playbook entries these ratings go against.'
    )
    reply = complete(WRITER, [{"role": "user", "content": prompt}], json_output=True, temperature=0)
    return reply.json(), reply.total_tokens


def curate(persona: str, reflection: dict, playbook: Playbook) -> tuple[Edits, int]:
    """Curator: turns the Reflector's output into small edits; a lesson an entry already states is a vote, not a new entry."""
    prompt = (
        f"You maintain a playbook of what {READER_ROLES[persona]} wants from an AI news digest. "
        "You may only add entries or vote on existing ones; never rewrite or merge entries.\n\n"
        f"Current playbook entries:\n{_entries_text(playbook)}\n\n"
        f"New lessons:\n{json.dumps(reflection.get('lessons', []), ensure_ascii=False)}\n"
        f"Entries the ratings support: {reflection.get('supported', [])}\n"
        f"Entries the ratings contradict: {reflection.get('contradicted', [])}\n\n"
        "Return JSON with three keys:\n"
        '- "add": lessons no existing entry already states, each as one short imperative line.\n'
        '- "helpful": ids of entries that are supported, including entries a new lesson restates.\n'
        '- "harmful": ids of entries that are contradicted.'
    )
    reply = complete(WRITER, [{"role": "user", "content": prompt}], json_output=True, temperature=0)
    edits = reply.json()
    return Edits(
        add=[str(x) for x in edits.get("add", [])],
        helpful=[str(x) for x in edits.get("helpful", [])],
        harmful=[str(x) for x in edits.get("harmful", [])],
    ), reply.total_tokens


def render_feedback_log(rated_cards_by_round: list[list[dict]], budget_tokens: int) -> str:
    """Raw-log arm: rated cards verbatim, newest round first, cut to the token budget.

    `rated_cards_by_round` is oldest round first; each card has title, rating and reason.
    """
    lines: list[str] = []
    for round_cards in reversed(rated_cards_by_round):
        for card in round_cards:
            line = f"- rated {card['rating']}/5: {card['title']}. Reason: {card['reason']}"
            if approx_tokens("\n".join([*lines, line])) > budget_tokens:
                return "\n".join(lines)
            lines.append(line)
    return "\n".join(lines)
