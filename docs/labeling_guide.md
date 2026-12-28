# Labeling guide — AI news extraction

One page of rules for turning a news item into a label. Every label in the
test set is written by a person following this guide; the model's output is
then compared against it. If two people following this guide disagree on an
item, the guide (not the person) needs fixing.

Label **only what the source text says**. Do not use outside knowledge, the
URL, or what you remember about the product.

## Which items get labeled

Include an item only if it is about AI/ML (a model, method, dataset, tool,
product, or the AI industry). Skip everything else (e.g. an iPad launch, a
3D-printed rocket). Skip items whose text is empty or only a link.

## Fields

### 1. MATURITY — exactly one of four values

| Value | Use when the source describes… |
|---|---|
| `research` | a paper, prototype, experiment, benchmark or evaluation study. Released code on GitHub is still `research`. |
| `beta` | something people outside the authors can use now, but marked preview, beta, experimental, early access, waitlist or limited rollout. |
| `production` | something generally available (a shipped product, feature, model or library release with no preview label), or deployed by a named organisation (customer case study). |
| `not_tech` | no specific technology: grants, partnerships, policy, funding, hiring, events, opinion pieces, discussion threads. |

Tie-breakers: if one technology is described at two stages, label the most
mature stage the source says is available **now**. If you can't tell between
two values, pick the less mature one.

### 2. RESULTS — a list of (benchmark, number) pairs, possibly empty

Record every result **of the work itself** that is tied to a **named**
benchmark, dataset or evaluation.

- Copy the number as written, with its unit: `80.2%`, `+7.5 NDCG@10`.
- Skip numbers for baselines or competitors (only the work's own results).
- Skip numbers with no named evaluation ("98% less context", "70.4% overall").
- Skip sizes and counts that are not outcomes ("300 tasks", "21B parameters").
- If there are none, the list is empty. Empty is a normal, correct answer.

### 3. GITHUB_URL — one URL or `none`

The `github.com/<owner>/<repo>` link to the work's own code, if the source
gives one. `github.io` pages, Hugging Face links and links to other people's
repos don't count.

## Fields deliberately left out

- **REPLACES** — we could not write a rule two people would apply the same
  way ("compares against a baseline" vs "claims to replace" vs "contrasts with
  prior methods"). It may still appear in digests, but it is not scored.
- **SOURCE_TYPE** — already in the input; scoring it gave free points.
- **LICENSE** — "unclear" for every item; it measured nothing.
- **MATURITY_EVIDENCE** — any sentence copied from the source passed the old
  check, so it rewarded nothing. Optional as a note to yourself; not scored.

## Worked examples (real items from the January–March 2026 data)

**arXiv — Omni-RRM (reward model).** The abstract reports "80.2% on
ShareGPT-Video", "66.8% on Audio-HH-RLHF and 65.0% on TA2T", "Overall accuracy
of 70.4%" and "+17.0% relative gain over its backbone".

```
MATURITY:   research
RESULTS:    (ShareGPT-Video, 80.2%), (Audio-HH-RLHF, 66.8%), (TA2T, 65.0%)
GITHUB_URL: none            # the link is a github.io page
```
"70.4% overall" and "+17.0%" are skipped: no named evaluation.

**arXiv — ContextCov.** "We evaluate ContextCov on SWE-bench Lite …
ContextCov achieves 88.3% constraint compliance (vs. 67.0% and 50.3%)."

```
MATURITY:   research
RESULTS:    (SWE-bench Lite, 88.3% constraint compliance)
GITHUB_URL: https://github.com/reSHARMA/ContextCov
```
Keep the unit words: 88.3% is a compliance rate, not a SWE-bench solve rate.
67.0% and 50.3% are baselines, so skip them.

**OpenAI blog — Descript dubbing.** "exports … increased 15%, and duration
adherence improved by 13 to 43 percentage points."

```
MATURITY:   production      # deployed by a named company
RESULTS:    (empty)         # no named benchmark or evaluation
GITHUB_URL: none
```

**DeepMind blog — Lyria 3.** "rolling out today in beta in the Gemini app."

```
MATURITY:   beta
RESULTS:    (empty)
GITHUB_URL: none
```

**OpenAI blog — EMEA Youth & Wellbeing Grant.** A €500,000 funding program.

```
MATURITY:   not_tech
RESULTS:    (empty)
GITHUB_URL: none
```

## Checking labels (for a second person)

1. Label 20 items picked at random, **without** looking at anyone else's
   labels or the model's output.
2. Compare field by field with the first labeler. MATURITY: same value?
   RESULTS: same pairs? GITHUB_URL: same link?
3. Agreement below ~80% on a field means the rule for that field is unclear:
   fix the guide, then relabel that field.
