"""Scores an extraction against a hand label.

The fields and their rules come from docs/labeling_guide.md:

* MATURITY: one of research, beta, production, not_tech. Scored by exact match.
* RESULTS: a list of (benchmark, number) pairs, possibly empty. Scored by F1
  over pairs; an empty prediction for an empty label is fully correct.
* GITHUB_URL: the work's own github.com/<owner>/<repo>, or none. Scored by
  exact match after normalisation.

Every prompt, optimizer and baseline writes its answer in one text format, so
they are all parsed and scored the same way:

    MATURITY: research
    RESULTS: (ShareGPT-Video, 80.2%); (TA2T, 65.0%)
    GITHUB_URL: none

Example:
    gold = Extraction.from_label(label_record)       # from the labeling page
    pred = parse_extraction(model_output_text)
    score = score_item(pred, gold)                   # per-field scores + problems
    report = score_dataset(predictions, labels)      # per-field means over items
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

MATURITY_VALUES = ("research", "beta", "production", "not_tech")
FIELD_NAMES = ("maturity", "results", "github_url")

_NONE_SPELLINGS = {"", "none", "n/a", "na", "null", "-", "empty", "(empty)", "[]"}
_BENCHMARK_FILLER = {
    "the", "on", "benchmark", "benchmarks", "dataset", "datasets",
    "test", "set", "eval", "evaluation", "suite", "split",
}
_GITHUB_REPO_RE = re.compile(r"github\.com/([\w.\-]+)/([\w.\-]+)", re.IGNORECASE)
# A number not glued to a preceding letter or "@": skips "NDCG@10" and "Top-1".
_NUMBER_RE = re.compile(r"(?<![A-Za-z@\d.])([+\-−]?\d[\d,]*(?:\.\d+)?)(\s*%)?")
_PAIR_RE = re.compile(r"\(([^()]*)\)")
_PAIR_SPLIT_RE = re.compile(r"^(.*?),\s*([+\-−]?\d.*)$")


@dataclass(frozen=True)
class Extraction:
    maturity: str
    results: tuple[tuple[str, str], ...]
    github_url: str

    @classmethod
    def from_fields(cls, maturity: str, results: str, github_url: str) -> Extraction:
        """Builds an extraction from the three raw field strings of the text format."""
        return cls(
            maturity=normalize_maturity(maturity),
            results=parse_results(results),
            github_url=normalize_github_url(github_url),
        )

    @classmethod
    def from_label(cls, record: dict) -> Extraction:
        """Builds the gold extraction from a record saved by tools/labeling/index.html."""
        return cls(
            maturity=normalize_maturity(record["maturity"]),
            results=tuple((r["benchmark"].strip(), r["value"].strip()) for r in record["results"]),
            github_url=normalize_github_url(record["github_url"]),
        )

    def text_fields(self) -> dict[str, str]:
        """The three fields as the strings of the text format, keyed by lower-case name."""
        return {
            "maturity": self.maturity,
            "results": "; ".join(f"({benchmark}, {value})" for benchmark, value in self.results) or "none",
            "github_url": self.github_url or "none",
        }

    def to_text(self) -> str:
        """Renders the extraction in the shared text format (used for few-shot examples)."""
        return "\n".join(f"{name.upper()}: {value}" for name, value in self.text_fields().items())


@dataclass(frozen=True)
class ItemScore:
    fields: dict[str, float]
    problems: list[str] = field(default_factory=list)

    @property
    def mean(self) -> float:
        return sum(self.fields.values()) / len(self.fields)


@dataclass(frozen=True)
class DatasetReport:
    """Per-field scores over a set of items.

    `results_f1` averages the per-item F1, so items with no results (where an
    empty answer is correct) count. The `pairs_*` scores pool all pairs across
    items and ignore empty-vs-empty agreement, so they show how well results
    are actually extracted. They are None when there is nothing to divide by.
    """

    n_items: int
    maturity_accuracy: float
    results_f1: float
    github_url_accuracy: float
    pairs_precision: float | None
    pairs_recall: float | None
    pairs_f1: float | None

    @property
    def mean(self) -> float:
        return (self.maturity_accuracy + self.results_f1 + self.github_url_accuracy) / 3


# ── Normalisation ─────────────────────────────────────────────────────────────


def _is_none(value: str) -> bool:
    return value.strip().strip(".`").lower() in _NONE_SPELLINGS


def normalize_maturity(value: str) -> str:
    """Lower-cases and unifies spellings; invalid values are kept so they score zero."""
    return value.strip(" \t.`*").lower().replace("-", "_").replace(" ", "_")


def normalize_github_url(value: str) -> str:
    """Returns https://github.com/<owner>/<repo> in lower case, '' for none.

    A value that is neither none nor a github.com repo (for example a
    github.io page) is kept as given, so it can only match an identical label.
    """
    if _is_none(value):
        return ""
    match = _GITHUB_REPO_RE.search(value)
    if not match:
        return value.strip().lower()
    owner, repo = match.group(1), match.group(2).rstrip(".")
    repo = repo.removesuffix(".git")
    return f"https://github.com/{owner}/{repo}".lower()


def normalize_benchmark(name: str) -> str:
    """'The SWE-bench Lite benchmark' → 'swe bench lite'."""
    tokens = re.sub(r"[^a-z0-9]+", " ", name.lower()).split()
    return " ".join(token for token in tokens if token not in _BENCHMARK_FILLER)


def primary_number(value: str) -> float | None:
    """The number a result reports: the first percentage if there is one, else the first number.

    '+7.5 NDCG@10' → 7.5, 'pass@1 of 45.2' → 45.2, '88.3% constraint compliance' → 88.3.
    """
    matches = list(_NUMBER_RE.finditer(value))
    if not matches:
        return None
    chosen = next((m for m in matches if m.group(2)), matches[0])
    text = chosen.group(1).replace("−", "-").replace("+", "").replace(",", "")
    return round(float(text), 6)


def parse_results(text: str) -> tuple[tuple[str, str], ...]:
    """'(MMLU, 80.2%); (TA2T, 65.0%)' → (('MMLU', '80.2%'), ('TA2T', '65.0%')); 'none' → ()."""
    if _is_none(text):
        return ()
    pairs = []
    for inner in _PAIR_RE.findall(text):
        match = _PAIR_SPLIT_RE.match(inner.strip())
        if match:
            pairs.append((match.group(1).strip(), match.group(2).strip()))
    return tuple(pairs)


def parse_extraction(text: str) -> Extraction:
    """Parses 'FIELD: value' lines; a missing field reads as empty (an invalid maturity)."""
    values = {"MATURITY": "", "RESULTS": "", "GITHUB_URL": ""}
    for line in text.splitlines():
        key, separator, value = line.partition(":")
        key = key.strip().strip("*-# ").upper().replace(" ", "_")
        if separator and key in values:
            values[key] = value.strip(" \t*`")
    return Extraction.from_fields(values["MATURITY"], values["RESULTS"], values["GITHUB_URL"])


# ── Scoring ───────────────────────────────────────────────────────────────────


def _pair_keys(pairs: tuple[tuple[str, str], ...]) -> Counter:
    return Counter(
        (normalize_benchmark(benchmark), number)
        for benchmark, value in pairs
        if (number := primary_number(value)) is not None
    )


def _matched_pairs(predicted: Extraction, gold: Extraction) -> int:
    return sum((_pair_keys(predicted.results) & _pair_keys(gold.results)).values())


def _f1(matched: int, n_predicted: int, n_gold: int) -> float:
    if n_predicted == 0 and n_gold == 0:
        return 1.0
    if matched == 0:
        return 0.0
    return 2 * matched / (n_predicted + n_gold)


def _describe(pairs: tuple[tuple[str, str], ...]) -> str:
    return "; ".join(f"({benchmark}, {value})" for benchmark, value in pairs) or "none"


def score_item(predicted: Extraction, gold: Extraction) -> ItemScore:
    problems = []

    maturity = float(predicted.maturity == gold.maturity)
    if predicted.maturity not in MATURITY_VALUES:
        problems.append(
            f"MATURITY '{predicted.maturity}' is not valid; use one of: {', '.join(MATURITY_VALUES)}."
        )
    elif not maturity:
        problems.append(f"MATURITY: answered '{predicted.maturity}', correct is '{gold.maturity}'.")

    matched = _matched_pairs(predicted, gold)
    results = _f1(matched, len(predicted.results), len(gold.results))
    if results < 1.0:
        problems.append(
            f"RESULTS: answered {_describe(predicted.results)}; correct is {_describe(gold.results)}. "
            "List only the work's own results on a named benchmark, with the number as written."
        )

    github_url = float(predicted.github_url == gold.github_url)
    if not github_url:
        problems.append(
            f"GITHUB_URL: answered '{predicted.github_url or 'none'}', "
            f"correct is '{gold.github_url or 'none'}'."
        )

    return ItemScore(
        fields={"maturity": maturity, "results": results, "github_url": github_url},
        problems=problems,
    )


def score_dataset(predictions: list[Extraction], labels: list[Extraction]) -> DatasetReport:
    if len(predictions) != len(labels) or not labels:
        raise ValueError(f"need equal, non-empty lists; got {len(predictions)} and {len(labels)}")
    scores = [score_item(p, g) for p, g in zip(predictions, labels, strict=True)]
    matched = sum(_matched_pairs(p, g) for p, g in zip(predictions, labels, strict=True))
    n_predicted = sum(len(p.results) for p in predictions)
    n_gold = sum(len(g.results) for g in labels)

    precision = matched / n_predicted if n_predicted else None
    recall = matched / n_gold if n_gold else None
    pairs_f1 = 2 * matched / (n_predicted + n_gold) if n_predicted + n_gold else None

    def field_mean(name: str) -> float:
        return sum(s.fields[name] for s in scores) / len(scores)

    return DatasetReport(
        n_items=len(scores),
        maturity_accuracy=field_mean("maturity"),
        results_f1=field_mean("results"),
        github_url_accuracy=field_mean("github_url"),
        pairs_precision=precision,
        pairs_recall=recall,
        pairs_f1=pairs_f1,
    )


def feedback_text(score: ItemScore) -> str:
    """Readable feedback on one item: what GEPA reflects on and TextGrad back-propagates."""
    head = f"Score {score.mean:.2f} of 1.00."
    if not score.problems:
        return head + " All three fields are correct."
    return head + "\n" + "\n".join(f"- {problem}" for problem in score.problems)
