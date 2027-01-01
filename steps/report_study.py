"""
Report the personalization study: mean simulated-reader rating per arm, with noise.

For each round and reader: every arm's mean card rating with a 95% bootstrap
confidence interval over cards, the mean of each of its runs, and the tokens
its digests used. Then the difference between the ACE arm and each other arm,
with its own bootstrap interval. Rounds without ratings are left out; every
run that exists is included.

Usage:
  uv run study-report

Output:
  artifacts/study/report.md
"""

from __future__ import annotations

import json
import random
from statistics import mean

from steps.run_study_round import PERSONAS, ROUNDS, STUDY_DIR

BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 0


def bootstrap_interval(values: list[float], other: list[float] | None = None) -> tuple[float, float]:
    """95% percentile interval of mean(values), or of mean(values) − mean(other) when other is given."""
    rng = random.Random(BOOTSTRAP_SEED)
    estimates = []
    for _ in range(BOOTSTRAP_SAMPLES):
        estimate = mean(rng.choices(values, k=len(values)))
        if other is not None:
            estimate -= mean(rng.choices(other, k=len(other)))
        estimates.append(estimate)
    estimates.sort()
    return estimates[int(0.025 * BOOTSTRAP_SAMPLES)], estimates[int(0.975 * BOOTSTRAP_SAMPLES) - 1]


def arm_results(round_name: str, persona: str) -> dict[str, dict]:
    """Arm → ratings of all its cards, mean rating per run, and digest tokens."""
    ratings = json.loads((STUDY_DIR / "ratings" / round_name / f"{persona}.json").read_text())
    arms: dict[str, dict] = {}
    for path in sorted((STUDY_DIR / "digests" / round_name / persona).glob("*.json")):
        digest = json.loads(path.read_text())
        scores = [ratings[f"{digest['arm']}_run{digest['run']}_{card['item']}"]["rating"] for card in digest["cards"]]
        arm = arms.setdefault(digest["arm"], {"ratings": [], "run_means": [], "tokens": 0})
        arm["ratings"].extend(scores)
        arm["run_means"].append(mean(scores) if scores else float("nan"))
        arm["tokens"] += sum(digest["usage"].values())
    return arms


def _learning_tokens() -> list[str]:
    lines = []
    for path in sorted((STUDY_DIR / "playbooks").glob("*_reflection.json")):
        tokens = json.loads(path.read_text())["tokens"]
        lines.append(f"- {path.stem.replace('_reflection', '')}: Reflector {tokens['reflector']}, "
                     f"Curator {tokens['curator']} tokens")
    return lines


def report_lines() -> list[str]:
    lines = [
        "# Personalization study: simulated-reader ratings",
        "",
        "Ratings (1–5) are given by a simulated reader, an OpenAI model reading a private taste",
        "profile; see PLAN.md, Phase 5. Intervals are 95% bootstrap intervals over cards.",
    ]
    for round_name in ROUNDS:
        if not (STUDY_DIR / "ratings" / round_name).exists():
            continue
        for persona in PERSONAS:
            arms = arm_results(round_name, persona)
            lines += [
                "", f"## Round {round_name}, {persona}", "",
                "| Arm | Cards | Mean rating | 95% interval | Run means | Digest tokens |",
                "|---|---|---|---|---|---|",
            ]
            for arm, result in arms.items():
                low, high = bootstrap_interval(result["ratings"])
                runs = ", ".join(f"{m:.2f}" for m in result["run_means"])
                lines.append(f"| {arm} | {len(result['ratings'])} | {mean(result['ratings']):.2f} "
                             f"| {low:.2f}–{high:.2f} | {runs} | {result['tokens']} |")
            if "ace" in arms:
                lines += ["", "| ACE minus | Difference | 95% interval |", "|---|---|---|"]
                for arm, result in arms.items():
                    if arm == "ace":
                        continue
                    difference = mean(arms["ace"]["ratings"]) - mean(result["ratings"])
                    low, high = bootstrap_interval(arms["ace"]["ratings"], result["ratings"])
                    lines.append(f"| {arm} | {difference:+.2f} | {low:+.2f} to {high:+.2f} |")
    learning = _learning_tokens()
    if learning:
        lines += ["", "## Cost of learning the playbooks", "", *learning]
    return lines


def main() -> None:
    path = STUDY_DIR / "report.md"
    path.write_text("\n".join(report_lines()) + "\n", encoding="utf-8")
    print(f"✓ {path}")


if __name__ == "__main__":
    main()
