"""
Prompt Optimizer — SIMBA edition
==================================
Runs SIMBA on the train split of the hand-labeled items and optimizes
the domain-level "AI Knowledge Extractor" prompt. The test split is never
loaded here.

SIMBA (Stochastic Mini-Batch Ascent) outperforms MIPROv2 on small
datasets (15–30 examples) — it iterates locally instead of searching
for a global optimum via Bayesian Optimization.

Output:
  prompts/extractor_optimized.json   ← optimized prompt
  prompts/optimization_log.json      ← optimization history
  prompts/before_after.md            ← before/after comparison (for blog)

Usage:
  uv run optimize

generate_digests.py automatically loads the optimized prompt
if the file exists; otherwise it falls back to the hardcoded prompt.
"""

import json
import os
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import dspy
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent))
from lib.extraction_metric import Extraction, score_item
from lib.labeled_items import LabeledItem, load_labeled_items, split_train_validation

load_dotenv()

ROOT         = Path(__file__).parent.parent
PROMPTS_DIR  = ROOT / "artifacts" / "prompts"

# ── DSPy setup ────────────────────────────────────────────────────────────────

_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini")
if _PROVIDER == "ollama":
    _DEFAULT_MODEL = "ollama/qwen3.6:35b-a3b-q4_K_M"
    _LM_KWARGS     = {"api_base": "http://localhost:11434"}
elif _PROVIDER == "mlx":
    _DEFAULT_MODEL = "openai/unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit"
    _LM_KWARGS     = {"api_base": "http://localhost:8888/v1"}
elif _PROVIDER == "gemini-openai":
    # Gemini's OpenAI-compatible endpoint: the key goes in an Authorization header
    # instead of the URL, so a proxy or secret store can inject it.
    _DEFAULT_MODEL = "openai/gemini-3.5-flash"
    _LM_KWARGS     = {
        "api_base": "https://generativelanguage.googleapis.com/v1beta/openai/",
        # Retries ride out the endpoint's transient 503 "high demand" errors.
        "num_retries": 6,
    }
else:
    _DEFAULT_MODEL = "gemini/gemini-2.5-flash"
    _LM_KWARGS     = {}
_MODEL          = os.environ.get("MODEL") or _DEFAULT_MODEL
OPTIMIZER_MODEL = _MODEL
STUDENT_MODEL   = _MODEL


# ── DSPy Signature ────────────────────────────────────────────────────────────

class AINewsExtractor(dspy.Signature):
    """
    Extract structured factual knowledge from an AI news item.
    Only extract what the source states; never use outside knowledge.
    """
    title:   str = dspy.InputField(desc="Title of the AI news item")
    source:  str = dspy.InputField(desc="Source name (arXiv, a blog, HackerNews)")
    date:    str = dspy.InputField(desc="Publication date")
    content: str = dspy.InputField(desc="Full content or abstract of the item")

    maturity:   str = dspy.OutputField(desc="One of: research | beta | production | not_tech")
    results:    str = dspy.OutputField(
        desc="The work's own results on named benchmarks as (benchmark, number) pairs "
             "separated by '; ', e.g. (MMLU, 80.2%); (GSM8K, 91.0%). Write none if there are none."
    )
    github_url: str = dspy.OutputField(desc="https://github.com/<owner>/<repo> of the work's own code, or none")


# ── DSPy Program ──────────────────────────────────────────────────────────────

class ExtractorProgram(dspy.Module):
    def __init__(self):
        self.extractor = dspy.ChainOfThought(AINewsExtractor)

    def forward(self, title, source, date, content):
        return self.extractor(
            title=title, source=source, date=date, content=content
        )


# ── Metric — what SIMBA optimizes ─────────────────────────────────────────────
#
# Scoring lives in lib/extraction_metric.py, shared with GEPA and TextGrad, so
# all three optimizers are judged by the same rules (see compare_optimizers.py).


def to_extraction(fields) -> Extraction:
    """A dspy.Example or dspy.Prediction's three output fields → Extraction."""
    return Extraction.from_fields(fields.maturity, fields.results, fields.github_url)


def extraction_metric(example: dspy.Example, prediction, trace=None) -> float:
    return score_item(to_extraction(prediction), to_extraction(example)).mean


# ── Load trainset ─────────────────────────────────────────────────────────────

def to_example(labeled: LabeledItem) -> dspy.Example:
    item = labeled.item
    return dspy.Example(
        title   = item["title"],
        source  = item["source"],
        date    = item["date"],
        content = item["content"],
        **labeled.gold.text_fields(),
    ).with_inputs("title", "source", "date", "content")


def load_trainset() -> tuple[list[dspy.Example], list[dspy.Example]]:
    """Train-split items, divided into items SIMBA tunes on and items that check progress."""
    tune, validate = split_train_validation(load_labeled_items("train"))
    print(f"  Tune: {len(tune)} | Validate: {len(validate)}")
    return [to_example(x) for x in tune], [to_example(x) for x in validate]


# ── Run SIMBA ─────────────────────────────────────────────────────────────────

def run_simba(
    program:      dspy.Module,
    trainset:     list[dspy.Example],
    devset:       list[dspy.Example],
    optimizer_lm: dspy.LM,
) -> tuple[dspy.Module, dict]:
    """
    Runs the SIMBA optimizer.

    SIMBA vs MIPROv2 on small datasets:
    - Does not require a large validation set
    - Iterates locally — cheaper and faster
    - Generates self-reflective rules instead of searching the space globally

    optimizer_lm is passed as prompt_model to SIMBA, so it is used only
    during compilation. The student LM (configured globally via dspy.configure)
    is used for inference after optimization.
    """
    optimizer = dspy.SIMBA(
        metric       = extraction_metric,
        bsize        = min(8, len(trainset)),   # mini-batch size
        max_steps    = 12,                      # correct param name (not num_steps)
        prompt_model = optimizer_lm,            # cheaper Flash model for compilation
    )

    print(f"\n  Running SIMBA...")
    print(f"  Mini-batch size: {min(8, len(trainset))}")
    print(f"  Steps: 12")
    print(f"  Optimizer model: {OPTIMIZER_MODEL}")
    print(f"  Student model:   {STUDENT_MODEL}")
    print()

    # Baseline score before optimization
    baseline_scores = [
        extraction_metric(ex, program(**ex.inputs()))
        for ex in devset[:5]
    ]
    baseline_avg = sum(baseline_scores) / len(baseline_scores)
    print(f"  Baseline score (dev, n=5): {baseline_avg:.3f}")

    optimized = optimizer.compile(
        program,
        trainset=trainset,
    )

    # Score after optimization (uses student LM, configured globally)
    optimized_scores = [
        extraction_metric(ex, optimized(**ex.inputs()))
        for ex in devset
    ]
    optimized_avg = sum(optimized_scores) / len(optimized_scores)
    print(f"  Optimized score (dev, n={len(devset)}): {optimized_avg:.3f}")
    print(f"  Improvement: {optimized_avg - baseline_avg:+.3f}")

    log = {
        "baseline_score":  round(baseline_avg, 3),
        "optimized_score": round(optimized_avg, 3),
        "improvement":     round(optimized_avg - baseline_avg, 3),
        "trainset_size":   len(trainset),
        "devset_size":     len(devset),
    }

    return optimized, log


# ── Save results ──────────────────────────────────────────────────────────────

def save_optimized_prompt(
    original:  dspy.Module,
    optimized: dspy.Module,
    log:       dict,
) -> None:
    """
    Saves the optimized prompt in a format that generate_digests.py
    can load in place of the hardcoded system prompt.
    """
    PROMPTS_DIR.mkdir(exist_ok=True)

    # Extract optimized instructions from the DSPy program
    opt_instructions = ""
    opt_demos        = []

    if hasattr(optimized, "extractor"):
        predictor = optimized.extractor
        if hasattr(predictor, "signature") and predictor.signature.instructions:
            opt_instructions = predictor.signature.instructions
        if hasattr(predictor, "demos") and predictor.demos:
            for demo in predictor.demos[:3]:
                demo_dict = {}
                for field in ["title", "source", "date", "content",
                              "maturity", "results", "github_url"]:
                    if hasattr(demo, field):
                        demo_dict[field] = getattr(demo, field)
                if demo_dict:
                    opt_demos.append(demo_dict)

    result = {
        "generated_at":           datetime.now(timezone.utc).isoformat(),
        "optimizer":              "SIMBA",
        "student_model":          STUDENT_MODEL,
        "optimizer_model":        OPTIMIZER_MODEL,
        "reflection_model":       None,   # SIMBA has no separate reflection/gradient model
        "optimized_instructions": opt_instructions,
        "few_shot_demos":         opt_demos,
        "optimization_log":       log,
    }

    prompt_path = PROMPTS_DIR / "extractor_optimized.json"
    prompt_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\n  ✓  {prompt_path}")

    log_path = PROMPTS_DIR / "optimization_log.json"
    log_path.write_text(json.dumps(
        {**log, "generated_at": result["generated_at"]},
        indent=2
    ))
    print(f"  ✓  {log_path}")

    write_before_after(opt_instructions, opt_demos, log)


def write_before_after(
    optimized_instructions: str,
    demos:                  list[dict],
    log:                    dict,
) -> None:
    """Generates a readable before/after comparison for the blog post."""

    original_instructions = textwrap.dedent("""
        Extract structured factual knowledge from an AI news item.
        Only extract what the source states; never use outside knowledge.
    """).strip()

    lines = [
        "# SIMBA Optimization — Before / After",
        "",
        "## Optimization Results",
        "",
        f"- Baseline score:  {log['baseline_score']}",
        f"- Optimized score: {log['optimized_score']}",
        f"- Improvement:     {log['improvement']:+.3f}",
        f"- Trainset size:   {log['trainset_size']} examples",
        "",
        "---",
        "",
        "## Before — Original Instructions",
        "",
        "```",
        original_instructions,
        "```",
        "",
        "## After — SIMBA-Optimized Instructions",
        "",
        "```",
        optimized_instructions or "(no change — baseline already optimal)",
        "```",
        "",
    ]

    if demos:
        lines += [
            "## Few-Shot Examples Added by SIMBA",
            "",
            f"SIMBA added {len(demos)} few-shot example(s) to the prompt.",
            "",
        ]
        for i, demo in enumerate(demos, 1):
            lines += [
                f"### Example {i}",
                f"- Title: {demo.get('title', '?')[:60]}",
                f"- Maturity: {demo.get('maturity', '?')}",
                f"- Results: {demo.get('results', '?')}",
                "",
            ]

    lines += [
        "---",
        "",
        "## What This Means",
        "",
        (
            "The optimized instructions are what `generate_digests.py` will use "
            "instead of the hand-written system prompt. SIMBA found these by "
            "iterating over mini-batches of training examples and generating "
            "self-reflective improvement rules — no manual prompt engineering required."
        ),
        "",
        (
            "ACE then personalizes on top of this optimized extractor: "
            "Alex sees a REPLICATOR CARD, Jordan sees a DECISION BRIEF. "
            "The extracted facts (maturity, benchmark results, GitHub link) "
            "come from SIMBA. The persona lens comes from ACE."
        ),
    ]

    path = PROMPTS_DIR / "before_after.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  ✓  {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    out_path = PROMPTS_DIR / "extractor_optimized.json"
    if out_path.exists():
        data  = json.loads(out_path.read_text())
        score = data.get("optimization_log", {}).get("optimized_score", "?")
        print(f"\n⏭  extractor_optimized.json already exists (score={score})")
        print(f"   Delete the file to re-run.")
        return

    print(f"\nPrompt Optimizer — SIMBA")
    print(f"{'═' * 60}")

    if _PROVIDER in ("ollama", "mlx", "gemini-openai"):
        api_key = os.environ.get("LLM_API_KEY", "fake")
    else:
        api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY not set\n"
            "  export GEMINI_API_KEY='your_key'\n"
            "  or add it to .env\n"
            "  To run locally without a key: LLM_PROVIDER=ollama or LLM_PROVIDER=mlx"
        )

    # Student LM — used for inference after optimization
    student_lm   = dspy.LM(STUDENT_MODEL,   api_key=api_key, **_LM_KWARGS)
    # Optimizer LM — cheaper model used only during SIMBA compilation
    optimizer_lm = dspy.LM(OPTIMIZER_MODEL, api_key=api_key, **_LM_KWARGS)
    dspy.configure(lm=student_lm)

    print(f"\nLoading train split...")
    trainset, devset = load_trainset()

    program = ExtractorProgram()

    optimized, log = run_simba(program, trainset, devset, optimizer_lm)

    print(f"\nSaving results...")
    save_optimized_prompt(program, optimized, log)

    print(f"\n{'═' * 60}")
    print(f"  Optimization complete!")
    print(f"  Score: {log['baseline_score']} → {log['optimized_score']} "
          f"({log['improvement']:+.3f})")
    print(f"\n  Next step: uv run gen-digests")
    print(f"  (automatically loads the optimized prompt)")
    print(f"{'═' * 60}\n")


if __name__ == "__main__":
    main()
