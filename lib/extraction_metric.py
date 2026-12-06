"""
Shared extraction metric — the single rubric every optimizer is judged by.

Used by:
  steps/generate_trainset.py         → score_self_consistency()  (approve / flag synthetic labels)
  steps/optimize_prompts.py  (SIMBA) → score_against_expected()
  steps/optimize_prompts_gepa.py     → score_against_expected() + feedback_text()
  steps/optimize_prompts_textgrad.py → score_against_expected() + feedback_text()
  steps/compare_optimizers.py        → via optimize_prompts.extraction_metric

Design notes
------------
The first version of this rubric gave full credit for "N/A" in BENCHMARK and
RESULT regardless of what the source said, and only accepted 10 named
benchmarks. On real arXiv/RSS data that made N/A the correct answer almost
every time: every trainset example ended up BENCHMARK=N/A, the baseline
scored ~0.97, and the optimizers had nothing to learn.

This version:
  * accepts any benchmark that is *named in the source* (KNOWN_BENCHMARKS is
    only used to normalise spelling), so quantitative items can be labelled;
  * scores N/A against the expected answer — missing a benchmark the label
    has is an error, not a free point;
  * checks grounding: a benchmark, number or GitHub URL that does not appear
    in the source is treated as a hallucination;
  * never lets an invalid enum (e.g. MATURITY: n/a) pass validation.

All dicts use UPPER_CASE field names, matching the <EXTRACT> block format.
"""

from __future__ import annotations

import re
from typing import Any

# ── Field vocabulary ──────────────────────────────────────────────────────────

FIELDS = [
    "SOURCE_TYPE", "MATURITY", "BENCHMARK", "RESULT",
    "REPLACES", "GITHUB_URL", "LICENSE", "MATURITY_EVIDENCE",
]

MATURITY_VALUES = {"research", "beta", "production"}
SOURCE_TYPES    = {"arxiv", "blog", "hackernews", "other"}
LICENSE_VALUES  = {"MIT", "Apache", "proprietary", "unclear"}

# Canonical spellings for common benchmarks. Not an allow-list: any benchmark
# named in the source is valid. Lower-cased key → canonical name.
KNOWN_BENCHMARKS = {
    "MMLU", "MMLU-Pro", "HumanEval", "MBPP", "GSM8K", "MATH", "SWE-bench",
    "SWE-bench Verified", "HELM", "BIG-Bench", "BBH", "OSWorld", "WebArena",
    "GPQA", "LiveCodeBench", "ARC-AGI", "AIME", "HellaSwag", "TruthfulQA",
    "MT-Bench", "Arena-Hard", "TAU-bench", "Terminal-Bench", "ImageNet",
    "COCO", "AppWorld",
}
_BENCH_CANON = {b.lower(): b for b in KNOWN_BENCHMARKS}

NA = "N/A"
_NA_SPELLINGS = {"", "n/a", "na", "none", "null", "not mentioned", "not applicable", "-", "unknown"}
_GENERIC_EVIDENCE = ("not mentioned", "no information", "unclear from source", "n/a", "not stated")

PASS_THRESHOLD = 0.8   # used by generate_trainset for auto-approval
CEILING        = 0.9   # baseline above this → trainset too easy to optimise against

# ── Normalisation ─────────────────────────────────────────────────────────────


def _is_na(value: Any) -> bool:
    return str(value or "").strip().strip(".").lower() in _NA_SPELLINGS


def normalize_field(field: str, value: Any) -> str:
    """Canonicalise one field value. Invalid enums are kept (lower-cased) so they can be flagged."""
    v = str(value or "").strip().strip("`").strip()
    if _is_na(v):
        # LICENSE has no N/A — the rubric expects "unclear" instead
        return "unclear" if field == "LICENSE" else NA

    if field in ("MATURITY", "SOURCE_TYPE"):
        v = v.lower().split()[0].strip(".,;:")
        if field == "SOURCE_TYPE" and v in {"hn", "hacker", "hacker_news", "hackernews"}:
            v = "hackernews"
        return v

    if field == "LICENSE":
        low = v.lower()
        if low.startswith("mit"):
            return "MIT"
        if low.startswith("apache"):
            return "Apache"
        if low in {"proprietary", "closed", "commercial"}:
            return "proprietary"
        if low == "unclear":
            return "unclear"
        return v  # invalid, flagged later

    if field == "BENCHMARK":
        return _BENCH_CANON.get(v.lower(), v)

    if field == "GITHUB_URL":
        m = re.search(r"github\.com/[\w.\-]+/[\w.\-]+", v)
        return ("https://" + m.group(0).rstrip(".")) if m else v

    return v


def normalize(d: dict) -> dict:
    """Normalise an UPPER_CASE field dict; missing fields become N/A ("unclear" for LICENSE)."""
    upper = {str(k).strip().upper().replace(" ", "_"): v for k, v in (d or {}).items()}
    return {f: normalize_field(f, upper.get(f)) for f in FIELDS} | {
        k: v for k, v in upper.items() if k not in FIELDS
    }


# ── Parsing helpers ───────────────────────────────────────────────────────────


def parse_extraction(text: str) -> dict:
    """Parse 'FIELD: value' lines (optionally inside <EXTRACT> … </EXTRACT>) into a normalised dict."""
    if "<EXTRACT>" in text and "</EXTRACT>" in text:
        text = text.split("<EXTRACT>", 1)[1].split("</EXTRACT>", 1)[0]
    raw: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        key = key.strip().strip("*-# ").upper().replace(" ", "_")
        if key and val.strip():
            raw[key] = val.strip()
    return normalize(raw)


def _attrs_to_dict(obj: Any) -> dict:
    return normalize({f: getattr(obj, f.lower(), None) for f in FIELDS})


def dspy_pred_to_dict(pred: Any) -> dict:
    """dspy.Prediction (lower_case attributes) → normalised UPPER_CASE dict."""
    return _attrs_to_dict(pred)


def dspy_example_to_dict(example: Any) -> dict:
    """dspy.Example expected outputs (lower_case attributes) → normalised UPPER_CASE dict."""
    return _attrs_to_dict(example)


# ── Grounding checks ──────────────────────────────────────────────────────────


def grounding_source(title: str, content: str) -> str:
    """Text a value must appear in to count as grounded.

    The extractor sees the title as well as the content, and HN items carry
    their headline number (e.g. "... by 98%") only in the title.

    Example:
        score_self_consistency(extract, grounding_source(item["title"], item["content"]))
    """
    return f"{title}\n{content}"


def _in_source(value: str, source: str) -> bool:
    return bool(value) and value.lower() in source.lower()


def _numbers(text: str) -> set[str]:
    return {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", text or "")}


def _result_grounded(result: str, source: str) -> bool:
    nums = _numbers(result)
    return bool(nums) and nums <= _numbers(source)


def _github_grounded(url: str, source: str) -> bool:
    m = re.search(r"github\.com/[\w.\-]+/[\w.\-]+", url or "")
    return bool(m) and m.group(0).lower().rstrip(".") in source.lower()


def _evidence_ok(evidence: str) -> bool:
    e = (evidence or "").strip()
    return len(e) >= 20 and not any(g in e.lower() for g in _GENERIC_EVIDENCE)


def _evidence_grounding(evidence: str, source: str) -> float:
    """Share of the evidence's content words that occur in the source (0..1)."""
    words = [w for w in re.findall(r"[a-z0-9]{4,}", (evidence or "").lower())]
    if not words:
        return 0.0
    src = (source or "").lower()
    return sum(w in src for w in words) / len(words)


# ── Rubric 1: self-consistency (no expected answer) ──────────────────────────


def score_self_consistency(extract: dict, source_content: str, require_all_fields: bool = True) -> dict:
    """
    Validates a synthetic label on its own: enums valid, grounded values, no
    hallucinated URLs/numbers. Used by generate_trainset to auto-approve.

    Returns {"score", "problems", "checks", "valid"}; valid=False means a hard
    failure (invalid enum or hallucination) that must never be auto-approved.
    """
    ex = normalize(extract)
    src = source_content or ""
    problems: list[str] = []
    hard_fail = False
    score = 0.0
    checks = 0

    if require_all_fields:
        raw_keys = {str(k).strip().upper() for k in (extract or {})}
        missing = [f for f in FIELDS if f not in raw_keys]
        checks += 1
        if missing:
            problems.append(f"Missing fields: {', '.join(missing)}")
        else:
            score += 1

    checks += 1
    if ex["MATURITY"] in MATURITY_VALUES:
        score += 1
    else:
        hard_fail = True
        problems.append(f"Invalid MATURITY: '{ex['MATURITY']}' (must be research/beta/production)")

    checks += 1
    if ex["SOURCE_TYPE"] in SOURCE_TYPES:
        score += 1
    else:
        hard_fail = True
        problems.append(f"Invalid SOURCE_TYPE: '{ex['SOURCE_TYPE']}'")

    checks += 1
    if ex["LICENSE"] in LICENSE_VALUES:
        score += 1
    else:
        hard_fail = True
        problems.append(f"Invalid LICENSE: '{ex['LICENSE']}' (must be MIT/Apache/proprietary/unclear)")

    checks += 1
    if ex["BENCHMARK"] == NA or _in_source(ex["BENCHMARK"], src):
        score += 1
    else:
        hard_fail = True
        problems.append(f"BENCHMARK '{ex['BENCHMARK']}' not found in source — possible hallucination")

    checks += 1
    if ex["RESULT"] == NA or _result_grounded(ex["RESULT"], src):
        score += 1
    else:
        hard_fail = True
        problems.append(f"RESULT '{ex['RESULT']}' contains numbers not in source — possible hallucination")

    checks += 1
    if ex["BENCHMARK"] != NA and ex["RESULT"] == NA and _numbers(src):
        problems.append("BENCHMARK set but RESULT is N/A although the source contains numbers — check")
    else:
        score += 1

    checks += 1
    if ex["GITHUB_URL"] == NA or _github_grounded(ex["GITHUB_URL"], src):
        score += 1
    else:
        hard_fail = True
        problems.append(f"GITHUB_URL '{ex['GITHUB_URL']}' not in source — possible hallucination")

    checks += 1
    if _evidence_ok(ex["MATURITY_EVIDENCE"]):
        score += 0.5 + 0.5 * (_evidence_grounding(ex["MATURITY_EVIDENCE"], src) >= 0.5)
        if _evidence_grounding(ex["MATURITY_EVIDENCE"], src) < 0.5:
            problems.append("MATURITY_EVIDENCE not grounded in source text")
    else:
        problems.append("MATURITY_EVIDENCE too short or generic")

    return {
        "score":    round(score / checks, 3),
        "problems": problems,
        "checks":   checks,
        "valid":    not hard_fail,
    }


# ── Rubric 2: prediction vs expected (what the optimizers maximise) ──────────


def _presence_match(field: str, pred: str, exp: str, src: str, grounded) -> tuple[float, str | None]:
    """Score a field where both 'is there a value?' and 'is it the right value?' matter."""
    p_na, e_na = pred == NA, exp == NA
    if p_na and e_na:
        return 1.0, None
    if p_na and not e_na:
        return 0.0, f"{field}: predicted N/A but the source supports '{exp}'"
    if not grounded(pred, src):
        return 0.0, f"{field}: '{pred}' is not supported by the source — do not invent values"
    if e_na:
        return 0.5, f"{field}: '{pred}' is grounded but the reference label has N/A — check relevance"
    if pred.lower() == exp.lower() or (field == "RESULT" and _numbers(pred) & _numbers(exp)):
        return 1.0, None
    return 0.5, f"{field}: predicted '{pred}', expected '{exp}'"


def score_against_expected(pred: dict, expected: dict, source_content: str) -> dict:
    """
    Scores a prediction against a reference label. Returns
    {"score": 0..1, "problems": [...], "fields": {FIELD: 0..1}}.
    """
    p = normalize(pred)
    e = normalize(expected)
    src = source_content or ""
    fields: dict[str, float] = {}
    problems: list[str] = []

    # Enums: half a point for a valid value, half for matching the label
    for f, allowed in (("SOURCE_TYPE", SOURCE_TYPES), ("MATURITY", MATURITY_VALUES), ("LICENSE", LICENSE_VALUES)):
        if p[f] not in allowed:
            fields[f] = 0.0
            problems.append(f"{f} '{p[f]}' is invalid — must be one of: {', '.join(sorted(allowed))}")
        elif p[f] == e[f] or e[f] not in allowed:
            fields[f] = 1.0
        else:
            fields[f] = 0.5
            hint = (" Beta needs a public API/demo; production needs documented external users."
                    if f == "MATURITY" else "")
            problems.append(f"{f}: predicted '{p[f]}', expected '{e[f]}'.{hint}")

    for f, grounded in (("BENCHMARK", _in_source), ("RESULT", _result_grounded), ("GITHUB_URL", _github_grounded)):
        fields[f], msg = _presence_match(f, p[f], e[f], src, grounded)
        if msg:
            problems.append(msg)

    # REPLACES: free text — reward agreeing on whether something is replaced
    if (p["REPLACES"] == NA) == (e["REPLACES"] == NA):
        fields["REPLACES"] = 1.0
    else:
        fields["REPLACES"] = 0.5
        problems.append(f"REPLACES: predicted '{p['REPLACES']}', expected '{e['REPLACES']}'")

    ev = p["MATURITY_EVIDENCE"]
    if not _evidence_ok(ev):
        fields["MATURITY_EVIDENCE"] = 0.0
        problems.append("MATURITY_EVIDENCE too short or generic — quote the phrase from CONTENT that justifies maturity")
    elif _evidence_grounding(ev, src) < 0.5:
        fields["MATURITY_EVIDENCE"] = 0.5
        problems.append("MATURITY_EVIDENCE is not grounded in the source — quote CONTENT, do not paraphrase loosely")
    else:
        fields["MATURITY_EVIDENCE"] = 1.0

    score = round(sum(fields.values()) / len(fields), 3)
    return {"score": score, "problems": problems, "fields": fields}


def feedback_text(result: dict) -> str:
    """Human/LLM-readable feedback — the 'textual gradient' for GEPA and TextGrad."""
    head = f"Extraction quality score: {result['score']:.2f}/1.0."
    if not result.get("problems"):
        return head + "\nAll fields correct. Maintain current extraction behaviour."
    return head + "\nIssues to fix:\n" + "\n".join(f"- {p}" for p in result["problems"])


def ceiling_warning(baseline: float) -> str | None:
    """Warn when the baseline leaves no headroom — optimizer comparisons are then mostly noise."""
    if baseline >= CEILING:
        return (
            f"⚠  Baseline {baseline:.3f} ≥ {CEILING} — the trainset is too easy for this metric. "
            "Improvements will be within noise; add harder examples (see review_report.md)."
        )
    return None
