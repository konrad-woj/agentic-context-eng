"""No-LLM baseline for the extraction task: keyword rules and regular expressions.

It sets the floor any prompt has to beat. Its rules are fixed here and are
never tuned on labeled items.

Example:
    extract(item["title"], item["content"], item["source_type"]).to_text()
"""

from __future__ import annotations

import re

from lib.extraction_metric import Extraction, normalize_github_url

_NOT_TECH_RE = re.compile(
    r"\b(grant|grants|funding|raises|raised|partnership|partners with|policy|hiring|acquires|acquisition)\b",
    re.IGNORECASE,
)
_BETA_RE = re.compile(
    r"\b(beta|preview|early access|waitlist|experimental|limited rollout)\b", re.IGNORECASE
)
_PRODUCTION_RE = re.compile(
    r"\b(generally available|now available|available today|rolling out|launch(es|ed)?|released)\b",
    re.IGNORECASE,
)
# "80.2% on ShareGPT-Video": a number, then "on"/"in", then a capitalised name.
_RESULT_RE = re.compile(
    r"(?P<value>[+\-]?\d+(?:\.\d+)?%?)\s+(?:on|in)\s+(?:the\s+)?"
    r"(?P<benchmark>[A-Z][\w\-]*(?:[ \-][A-Z0-9][\w\-]*)*)"
)
_GITHUB_RE = re.compile(r"https?://github\.com/[\w.\-]+/[\w.\-]+", re.IGNORECASE)


def _maturity(text: str, source_type: str) -> str:
    if _NOT_TECH_RE.search(text):
        return "not_tech"
    if source_type == "arxiv":
        return "research"
    if _BETA_RE.search(text):
        return "beta"
    if _PRODUCTION_RE.search(text):
        return "production"
    return "research"


def extract(title: str, content: str, source_type: str) -> Extraction:
    text = f"{title}\n{content}"
    results = tuple(
        dict.fromkeys((m.group("benchmark"), m.group("value")) for m in _RESULT_RE.finditer(text))
    )
    github = _GITHUB_RE.search(content)
    return Extraction(
        maturity=_maturity(text, source_type),
        results=results,
        github_url=normalize_github_url(github.group(0)) if github else "",
    )
