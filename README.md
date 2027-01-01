# agentic-context-eng

Demo: SIMBA (DSPy) + ACE for automated AI news digest — two personas, diverging playbooks.

## Setup

```bash
uv sync
cp .env.example .env   # add GEMINI_API_KEY
```

Requires Python 3.11+.

## Project structure

```
steps/        — pipeline step scripts (collect, train, optimize, digest, rate, score)
  optimize_prompts.py           — SIMBA optimizer (default, uv run optimize)
  optimize_prompts_gepa.py      — GEPA optimizer (alternative, uv run optimize-gepa)
  optimize_prompts_textgrad.py  — TextGrad optimizer (alternative, standalone PEP 723 script)
  compare_optimizers.py         — compares SIMBA/GEPA/TextGrad results (uv run compare-optimizers)
  run_study_round.py            — one round of the personalization study (uv run study-round A|B|C)
  report_study.py               — ratings per arm with bootstrap intervals (uv run study-report)
lib/          — shared library code
  extraction_metric.py — scores an extraction against a hand label, used by every optimizer above
  labeled_items.py     — reads the hand-labeled items, one split at a time
  regex_baseline.py    — no-LLM extraction baseline
  llm.py               — the study's two models: Gemini writer, OpenAI simulated reader
  digest_cards.py      — shared item pool, card layout and digest prompt for every arm
  playbook.py          — ACE playbook: Reflector, Curator, counters, time decay; raw feedback log
  simulated_reader.py  — rates cards from a reader's private taste profile
personas/     — reader taste profiles and hand-written notes (written before any digest)
  ace_two_layer.py, mipro_ace_pipeline.py — ACE reference architecture (see "ACE library" below)
artifacts/    — all generated data (gitignored)
  data/       — collected AI news snapshots
  labeling/   — items to label, exported labels, train/test split
  prompts/    — optimized extraction prompts (one file per optimizer) + optimizer_comparison.md
  digests/    — generated persona digests
  ratings/    — interactive ratings
  scores/     — feedback scores + playbooks
  study/      — personalization study: pools, digests, ratings, playbooks, report.md
docs/         — blog draft, reference docs
EXPERIMENT.md — log of alternative approaches tried on this branch (optimizers, ACE architecture)
pipeline.py   — pipeline runner
```

## Running the pipeline

Run the full pipeline end-to-end:

```bash
uv run pipeline
```

Or run individual steps:

```bash
uv run pipeline --step collect
uv run pipeline --step optimize
uv run pipeline --step gen-digests
uv run pipeline --step rate
uv run pipeline --step score
```

Resume from a specific step (runs that step and all subsequent ones):

```bash
uv run pipeline --from optimize
```

Individual step commands still work too:

```bash
uv run collect        # → artifacts/data/snapshot_*.json
uv run select-items   # → artifacts/labeling/items.json (then label them by hand)
uv run optimize       # → artifacts/prompts/extractor_optimized.json
uv run gen-digests    # → artifacts/digests/*.json  (6 files: 3 snapshots × 2 personas)
uv run rate           # interactive TUI — ~30 min, saves progress on quit
uv run score          # → artifacts/scores/playbook_diff.json + artifacts/playbooks/*.json
```

`optimize` needs the hand labels and the train/test split (see the next
section); it reads only the train split.

`gen-digests` falls back to a hardcoded prompt if `optimize` hasn't been run.
The SIMBA-optimized prompt produces better extractions but is not required.

## Study with human labels (in progress)

The extractor is graded against hand labels, not labels a model wrote.
Digest cards are rated by a simulated reader (an OpenAI model reading a
private taste profile), checked against 30 blind human ratings. `PLAN.md`
sets out the study; follow its phases.

```bash
uv run collect        # per-day arXiv, HN stories with article text
uv run select-items   # → artifacts/labeling/items.json (72 candidates, balanced)
```

Label the items in the labeling page (`tools/labeling/index.html`, published
as an artifact with its own storage), following `docs/labeling_guide.md`.
Export the saved labels to `artifacts/labeling/labels.json` and draw the
train/test split into `artifacts/labeling/split.json`.

The scorer (`lib/extraction_metric.py`) grades MATURITY by exact match,
RESULTS by F1 over (benchmark, number) pairs and GITHUB_URL by exact match,
and reports each field separately:

```python
from lib.extraction_metric import parse_extraction, score_dataset
report = score_dataset([parse_extraction(text) for text in outputs], [x.gold for x in items])
report.maturity_accuracy, report.results_f1, report.pairs_recall, report.github_url_accuracy
```

The personalization study compares four ways of adding what is known about a
reader to the digest prompt: nothing, a hand-written note, a raw log of past
ratings, and an ACE playbook with time decay. It needs, per reader,
`personas/<reader>_profile.md` (sections `## Taste` and `## From March 2026`)
and `personas/<reader>_note.md`, and an OpenAI key for the simulated reader
(injected by the network proxy, or `OPENAI_API_KEY`):

```bash
uv run study-round A    # static prompt only; ratings build the first playbook
uv run study-round B    # all arms, 3 runs each; playbook updated
uv run study-round C    # all arms, taste change in effect
uv run study-report     # → artifacts/study/report.md
```

## Alternative prompt optimizers

SIMBA is the pipeline default, but two alternatives are available for
comparison — see `EXPERIMENT.md` for the full writeup:

```bash
uv run optimize                              # SIMBA (default)
uv run optimize-gepa                         # GEPA — reflective/evolutionary (requires dspy>=3.0)
uv run steps/optimize_prompts_textgrad.py    # TextGrad — textual backpropagation
uv run compare-optimizers                    # compares whichever of the above have been run
```

All three tune on the same train split of the hand labels and are scored by
the same metric (`lib/extraction_metric.py`), so their results are directly
comparable. `gen-digests` defaults to SIMBA's output; set
`PROMPT_SOURCE=gepa` or `PROMPT_SOURCE=textgrad` to use a different
optimizer's result instead.

## Switching LLM provider

Set `LLM_PROVIDER` in `.env` (copy from `.env.example`).

| Provider       | `LLM_PROVIDER` | Default model                                | Key needed          |
|----------------|----------------|----------------------------------------------|---------------------|
| MLX (local)    | `mlx`          | `openai/unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit` | —                   |
| Ollama (local) | `ollama`       | `ollama/qwen3.6:35b-a3b-q4_K_M`              | —                   |
| Gemini         | `gemini`       | `gemini/gemini-2.5-flash`                    | `GEMINI_API_KEY`    |
| Gemini (OpenAI-compatible endpoint) | `gemini-openai` | `openai/gemini-3.5-flash` | `LLM_API_KEY` (a Gemini key) |
| Anthropic      | `api`          | set `MODEL`, e.g. `anthropic/claude-sonnet-4-20250514` | `ANTHROPIC_API_KEY` |
| OpenAI         | `api`          | set `MODEL`, e.g. `openai/gpt-4o`            | `OPENAI_API_KEY`    |

Override the default model by setting `MODEL` in `.env`. LiteLLM handles routing.
`ollama`, `mlx` and `gemini-openai` are the only values with special handling; any other value uses
`MODEL` as-is (and falls back to `gemini/gemini-2.5-flash` if `MODEL` is unset).
`gemini-openai` sends the key in an `Authorization` header instead of the URL, so it works
where the key is injected by a proxy or secret store (e.g. cloud sandboxes).

`optimize-gepa` and `optimize_prompts_textgrad.py` additionally use `REFLECTION_MODEL` for their reflection/gradient-generation step (defaults to a stronger tier of the same provider — e.g. `gemini-2.5-pro` when `LLM_PROVIDER=gemini`). `optimize-gepa` also reads `GEPA_AUTO` (`light`/`medium`/`heavy`, default `light`) as a cost/quality dial.

For MLX, start the inference server first (OpenAI-compatible, expected on port 8888):

```bash
unsloth studio -H 127.0.0.1 -p 8888
```

## ACE library

`lib/ace_two_layer.py` and `lib/mipro_ace_pipeline.py` use the ACE library from
https://github.com/ace-agent/ace. Install it manually:

```bash
git clone https://github.com/ace-agent/ace.git /tmp/ace

# Add package discovery config so setuptools only picks up the ace/ dir:
cat >> /tmp/ace/pyproject.toml << 'EOF'

[tool.setuptools.packages.find]
include = ["ace*"]
EOF

uv pip install /tmp/ace
```

The main pipeline (`collect` → `score`) does **not** require ACE.
Only the reference architecture files in `lib/` need it. The personalization
study does not use this library either: its Reflector and Curator are in
`lib/playbook.py`.
