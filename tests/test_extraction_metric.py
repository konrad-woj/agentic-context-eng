"""Tests for the extraction scorer (lib/extraction_metric.py) and the regex baseline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from lib import regex_baseline
from lib.extraction_metric import (
    Extraction,
    feedback_text,
    normalize_github_url,
    parse_extraction,
    primary_number,
    score_dataset,
    score_item,
)

CONTEXTCOV = Extraction(
    maturity="research",
    results=(("SWE-bench Lite", "88.3% constraint compliance"),),
    github_url="https://github.com/resharma/contextcov",
)
EMPTY_PRODUCTION = Extraction(maturity="production", results=(), github_url="")


def test_text_format_round_trips():
    text = CONTEXTCOV.to_text()
    assert text == (
        "MATURITY: research\n"
        "RESULTS: (SWE-bench Lite, 88.3% constraint compliance)\n"
        "GITHUB_URL: https://github.com/resharma/contextcov"
    )
    assert parse_extraction(text) == CONTEXTCOV
    assert parse_extraction(EMPTY_PRODUCTION.to_text()) == EMPTY_PRODUCTION


def test_parse_tolerates_markdown_and_missing_fields():
    parsed = parse_extraction("**Maturity:** Not tech.\n- Results: none")
    assert parsed == Extraction(maturity="not_tech", results=(), github_url="")
    assert parse_extraction("nothing useful").maturity == ""


def test_from_label_reads_the_labeling_page_record():
    record = {
        "key": "abc", "status": "labeled", "maturity": "research", "note": "",
        "results": [{"benchmark": "SWE-bench Lite ", "value": "88.3% constraint compliance"}],
        "github_url": "https://github.com/reSHARMA/ContextCov",
    }
    assert Extraction.from_label(record) == CONTEXTCOV


@pytest.mark.parametrize("value,expected", [
    ("80.2%", 80.2),
    ("+7.5 NDCG@10", 7.5),
    ("pass@1 of 45.2", 45.2),
    ("Top-1 accuracy 85.1%", 85.1),
    ("1,234 Elo", 1234.0),
    ("−3.2 points", -3.2),
    ("no number", None),
])
def test_primary_number(value, expected):
    assert primary_number(value) == expected


@pytest.mark.parametrize("raw,expected", [
    ("https://github.com/reSHARMA/ContextCov.git", "https://github.com/resharma/contextcov"),
    ("github.com/foo/bar.", "https://github.com/foo/bar"),
    ("none", ""),
    ("N/A", ""),
    ("https://omni-rrm.github.io/", "https://omni-rrm.github.io/"),
])
def test_normalize_github_url(raw, expected):
    assert normalize_github_url(raw) == expected


def test_perfect_answer_scores_one_on_every_field():
    score = score_item(CONTEXTCOV, CONTEXTCOV)
    assert score.fields == {"maturity": 1.0, "results": 1.0, "github_url": 1.0}
    assert score.problems == []


def test_empty_results_are_correct_when_the_label_is_empty():
    assert score_item(EMPTY_PRODUCTION, EMPTY_PRODUCTION).fields["results"] == 1.0
    spurious = Extraction("production", (("Internal eval", "15%"),), "")
    assert score_item(spurious, EMPTY_PRODUCTION).fields["results"] == 0.0


def test_pairs_match_on_benchmark_and_number_not_on_wording():
    reworded = Extraction("research", (("the SWE-bench Lite benchmark", "88.3%"),), CONTEXTCOV.github_url)
    assert score_item(reworded, CONTEXTCOV).fields["results"] == 1.0


def test_baseline_numbers_and_other_benchmarks_do_not_match():
    wrong_number = Extraction("research", (("SWE-bench Lite", "67.0%"),), CONTEXTCOV.github_url)
    wrong_benchmark = Extraction("research", (("SWE-bench", "88.3%"),), CONTEXTCOV.github_url)
    assert score_item(wrong_number, CONTEXTCOV).fields["results"] == 0.0
    assert score_item(wrong_benchmark, CONTEXTCOV).fields["results"] == 0.0


def test_partial_results_give_pair_f1():
    gold = Extraction("research", (("A", "1%"), ("B", "2%")), "")
    one_right_one_extra = Extraction("research", (("A", "1%"), ("C", "3%")), "")
    assert score_item(one_right_one_extra, gold).fields["results"] == pytest.approx(0.5)


def test_invalid_maturity_scores_zero_and_says_so():
    score = score_item(Extraction("alpha", (), ""), EMPTY_PRODUCTION)
    assert score.fields["maturity"] == 0.0
    assert "not valid" in feedback_text(score)


def test_dataset_report_keeps_fields_apart():
    labels = [CONTEXTCOV, EMPTY_PRODUCTION]
    always_empty = [
        Extraction("research", (), CONTEXTCOV.github_url),
        EMPTY_PRODUCTION,
    ]
    report = score_dataset(always_empty, labels)
    assert report.maturity_accuracy == 1.0
    assert report.github_url_accuracy == 1.0
    assert report.results_f1 == 0.5          # the empty item counts as correct
    assert report.pairs_recall == 0.0        # but no result was found
    assert report.pairs_precision is None    # nothing was predicted


# Short texts quoting the worked examples in docs/labeling_guide.md, with their labels.
GUIDE_EXAMPLES = [
    (
        "Omni-RRM", "arxiv",
        "Omni-RRM reaches 80.2% on ShareGPT-Video, 66.8% on Audio-HH-RLHF and 65.0% on TA2T. "
        "Overall accuracy of 70.4%, a +17.0% relative gain over its backbone. "
        "Project page: https://omni-rrm.github.io/",
        Extraction("research", (("ShareGPT-Video", "80.2%"), ("Audio-HH-RLHF", "66.8%"), ("TA2T", "65.0%")), ""),
    ),
    (
        "ContextCov", "arxiv",
        "We evaluate ContextCov on SWE-bench Lite. ContextCov achieves 88.3% constraint compliance "
        "(vs. 67.0% and 50.3%). Code: https://github.com/reSHARMA/ContextCov",
        CONTEXTCOV,
    ),
    (
        "Descript dubbing", "blog",
        "Descript uses the model for dubbing: exports increased 15%, and duration adherence "
        "improved by 13 to 43 percentage points.",
        EMPTY_PRODUCTION,
    ),
    (
        "Lyria 3", "blog",
        "Lyria 3 is rolling out today in beta in the Gemini app.",
        Extraction("beta", (), ""),
    ),
    (
        "EMEA Youth & Wellbeing Grant", "blog",
        "A €500,000 funding program for organisations working on youth wellbeing.",
        Extraction("not_tech", (), ""),
    ),
]


def test_regex_baseline_fails_where_the_guide_needs_judgement():
    predictions = [regex_baseline.extract(title, text, kind) for title, kind, text, _ in GUIDE_EXAMPLES]
    labels = [gold for *_, gold in GUIDE_EXAMPLES]
    by_title = {title: score_item(p, g) for (title, *_), p, g in zip(GUIDE_EXAMPLES, predictions, labels)}

    # "88.3% constraint compliance" has no "on <benchmark>" after the number.
    assert by_title["ContextCov"].fields["results"] == 0.0
    # A named company using the model is production; no keyword says so.
    assert by_title["Descript dubbing"].fields["maturity"] == 0.0
    # Simple cases are handled, so the baseline is a real floor, not zero.
    assert by_title["Omni-RRM"].mean == 1.0
    assert score_dataset(predictions, labels).mean < 0.9
