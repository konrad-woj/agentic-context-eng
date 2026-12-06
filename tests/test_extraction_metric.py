"""Tests for the shared extraction metric (lib/extraction_metric.py)."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

import lib.extraction_metric as m

SOURCE = (
    "Abstract: We present FooCoder, which reaches 72.4% on SWE-bench Verified, "
    "outperforming Agentless. The model is released under the MIT license. "
    "Code: https://github.com/foo/foocoder"
)

GOOD = {
    "SOURCE_TYPE": "arxiv",
    "MATURITY": "research",
    "BENCHMARK": "SWE-bench Verified",
    "RESULT": "72.4%",
    "REPLACES": "Agentless",
    "GITHUB_URL": "https://github.com/foo/foocoder",
    "LICENSE": "MIT",
    "MATURITY_EVIDENCE": "We present FooCoder, which reaches 72.4% on SWE-bench Verified",
}


def test_perfect_prediction_scores_one():
    r = m.score_against_expected(GOOD, GOOD, SOURCE)
    assert r["score"] == 1.0
    assert r["problems"] == []


def test_na_is_not_free_when_label_has_a_benchmark():
    pred = GOOD | {"BENCHMARK": "N/A", "RESULT": "N/A"}
    r = m.score_against_expected(pred, GOOD, SOURCE)
    assert r["fields"]["BENCHMARK"] == 0.0
    assert r["fields"]["RESULT"] == 0.0
    assert r["score"] < 0.8


def test_hallucinated_values_score_zero():
    pred = GOOD | {"RESULT": "91.0%", "GITHUB_URL": "https://github.com/other/repo", "BENCHMARK": "MMLU"}
    r = m.score_against_expected(pred, GOOD, SOURCE)
    assert r["fields"]["RESULT"] == 0.0
    assert r["fields"]["GITHUB_URL"] == 0.0
    assert r["fields"]["BENCHMARK"] == 0.0


def test_invalid_enum_fails_validation():
    bad = GOOD | {"MATURITY": "N/A"}
    r = m.score_self_consistency(bad, SOURCE)
    assert r["valid"] is False
    assert any("MATURITY" in p for p in r["problems"])


def test_valid_label_is_valid():
    r = m.score_self_consistency(GOOD, SOURCE)
    assert r["valid"] is True
    assert r["score"] >= m.PASS_THRESHOLD


def test_result_from_title_is_grounded():
    title = "MCP server that reduces Claude Code context consumption by 98%"
    content = "URL: https://example.com/context-mode\nPoints: 570 | Comments: 107"
    label = GOOD | {"BENCHMARK": "N/A", "RESULT": "98%", "GITHUB_URL": "N/A"}
    assert m.score_self_consistency(label, content)["valid"] is False
    assert m.score_self_consistency(label, m.grounding_source(title, content))["valid"] is True


@pytest.mark.parametrize("raw,field,expected", [
    ("n/a", "BENCHMARK", "N/A"),
    ("", "LICENSE", "unclear"),
    ("Apache 2.0", "LICENSE", "Apache"),
    ("Hacker News", "SOURCE_TYPE", "hackernews"),
    ("swe-bench", "BENCHMARK", "SWE-bench"),
    ("Production.", "MATURITY", "production"),
])
def test_normalize_field(raw, field, expected):
    assert m.normalize_field(field, raw) == expected


def test_parse_extraction_handles_extract_block():
    text = "noise\n<EXTRACT>\nMATURITY: Beta\nLICENSE: mit\n</EXTRACT>\ntrailing: x"
    d = m.parse_extraction(text)
    assert d["MATURITY"] == "beta"
    assert d["LICENSE"] == "MIT"
    assert d["BENCHMARK"] == "N/A"


def test_dspy_adapters_use_lowercase_attributes():
    obj = SimpleNamespace(**{k.lower(): v for k, v in GOOD.items()})
    assert m.dspy_pred_to_dict(obj)["BENCHMARK"] == "SWE-bench Verified"
    assert m.dspy_example_to_dict(obj)["LICENSE"] == "MIT"


def test_feedback_and_ceiling():
    r = m.score_against_expected(GOOD | {"MATURITY": "beta"}, GOOD, SOURCE)
    assert "MATURITY" in m.feedback_text(r)
    assert m.ceiling_warning(0.95) is not None
    assert m.ceiling_warning(0.7) is None
