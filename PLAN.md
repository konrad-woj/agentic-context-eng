# Plan — a study we can defend in a blog post

Two questions, each answered with held-out data, simple baselines and
reported noise:

1. **Extraction:** does automatic prompt optimization (SIMBA, GEPA, TextGrad)
   extract facts better than simple alternatives?
2. **Personalization:** does a playbook learned from a reader's ratings
   make their digests better than a static prompt, a hand-written persona
   note (the "skill" the blog argues against) and a raw log of past ratings?
   The reader is simulated from a written taste profile (Phase 5).

Earlier pipeline results (gen-trainset labels, any optimizer scores) are not
reused: the labels were the model's own drafts, and the metric gave free
points.

## Integrity rules

These hold for every phase, so results can't be tuned toward a conclusion:

- Item selection is a seeded random sample, stratified only by snapshot and
  source type. No preference for items with numbers or any other property
  that would favour a method.
- Filters (AI-related, minimum text length) are fixed in code before any
  labels or model outputs exist, and are not changed after seeing results.
- The labeler sees only the source text: no model output, no pre-filled
  fields.
- The train/test split is drawn once, with a fixed seed, after labeling and
  before any model is run. Test items are never used for prompts, few-shot
  demos, optimizer validation or choosing between runs.
- Every arm runs on the same items with the same text. Every run is reported,
  including bad ones.
- The item text the models see is checked against the collected source.
- The token budget, the decay half-life, the reader profiles, the
  hand-written notes and the simulated reader's prompt are fixed before the
  first digest and never tuned on ratings.
- Nothing tuned on the old model-labeled trainset (optimized prompts,
  demos) is reused: 7 of the 72 candidates also appear in it.

## Phase 0 — Agree the label definition

- [x] `docs/labeling_guide.md`: 3 scored fields (MATURITY with `not_tech`,
      RESULTS as a list of benchmark/number pairs, GITHUB_URL).
- [x] Decided: the author labels via a small private web page; no second
      human is available, so a different model family labels 20 items
      blind as the second labeler, disclosed as such in the post.

## Phase 1 — Data

- [x] arXiv: queried one day at a time, so every day of each window is
      represented.
- [x] HackerNews: linked article text fetched directly (GitHub pages via
      raw.githubusercontent.com); link-only items and self-posts dropped.
- [x] Lab blogs: feeds now list only recent posts, so entries from the April
      2026 collection (`backup/data`) are merged in; their text is re-fetched.
- [x] Keyword screen for AI-related items (`steps/select_label_items.py`);
      the labeler skips anything off-topic that gets through.
- [x] `uv run select-items`: 72 candidates, 8 per snapshot × source type,
      seeded. Labeling stops at ~60 usable labels; skips don't count.
- [x] `scripts/check_item_sources.py`: a sample of items re-fetched from
      source matches the stored text.
- [ ] Train/test split (30/30), drawn once after labeling, before any model
      output is looked at.

## Phase 2 — Human labels

- [x] Labeling page (`tools/labeling/index.html`): one item at a time, no
      model output shown, saves each label to the artifact's storage.
- [ ] Main labeler labels the items from scratch (~2 h).
- [ ] Second labeler (different model family, blind) labels 20 of them;
      report per-field agreement and fix the guide where it is below ~80%.
- [ ] Export the saved labels to `artifacts/labeling/labels.json`; draw the
      train/test split once into `artifacts/labeling/split.json`
      (`{"train": [keys], "test": [keys]}`, read by `lib/labeled_items.py`).

## Phase 3 — Metric

- [x] Rewrite `lib/extraction_metric.py` for the new schema: MATURITY
      accuracy, RESULTS pair F1 (benchmark name + numbers), GITHUB_URL exact.
      No free fields. Report per-field scores, not only the mean; pooled pair
      precision/recall show whether results are found at all.
- [x] Tests for the scoring rules and the no-LLM regex baseline
      (`lib/regex_baseline.py`), checked on the guide's worked examples.
      Whether it scores clearly below a good prompt is measured in Phase 4.
- [x] SIMBA, GEPA, TextGrad and compare-optimizers use the new schema and
      read only the train split; `gen-trainset` (model-written labels) is
      removed. TextGrad now sees the full item text like the other two.

## Phase 4 — Extraction study (question 1)

Same student model and the same 30 test items for every arm:

- [ ] No-LLM regex baseline
- [ ] Naive prompt (field names only)
- [ ] Guide prompt (the labeling guide pasted in, i.e. a well-written "skill")
- [ ] Few-shot (guide + 4 train examples)
- [ ] SIMBA, GEPA (validation set drawn from train, never test), TextGrad
      (fix the loss so feedback reaches the prompt; verify the prompt changes)
- [ ] 3 runs per arm; mean ± spread; paired bootstrap CI vs the guide prompt
- [ ] Cost (tokens, and $ if rates are known) and wall-clock per arm
      → `artifacts/prompts/optimizer_comparison.md`

## Phase 5 — Personalization study (question 2)

The cards are rated by a **simulated reader**, not by a person: rating ~170
cards by hand was too much time for the one person available. Each reader
(Alex, Jordan) has a private taste profile written by that person before any
digest is generated. An LLM from a different family than the digest writer
reads the profile and rates each card 1–5 with a one-line reason. The digest
writer never sees the profile. The result is "ACE learns a simulated reader's
taste"; the write-up says so.

| Role | Model |
|---|---|
| Digest writer, Reflector, Curator | gemini-3.5-flash |
| Simulated reader | gpt-5.5 (OpenAI) |

Arms, per persona; every learning arm gets the same token budget (500 tokens)
and the same feedback (rating + reason per card), so they differ only in how
feedback is kept:

| Arm | What is added to the static prompt |
|---|---|
| Static | nothing |
| Hand-written note | 3–5 lines summarising the profile as it stands before snapshot C, written by the profile's author before any rating |
| Raw feedback log | rated cards verbatim (title, rating, reason), newest first, cut to the budget |
| ACE playbook | entries from an LLM Reflector + Curator, with counters and time decay |

- [ ] Profiles and notes: written by the user and committed before the first
      digest. Each profile states the reader's taste and one change of taste
      that takes effect from snapshot C (so decay has a real shift to track).
      The note leaves that change out: it is the "just tell the system what
      you want" baseline that ACE must beat when taste moves.
- [x] Same item pool for both personas and every arm: a seeded sample of 39
      AI items per snapshot, 13 each from arXiv, HackerNews and blogs
      (`lib/digest_cards.py`).
- [x] One shared card layout: title, what it is, maturity, results, code
      link, why it matters to this reader. 8 cards per digest.
- [x] The added context reaches the prompt: `steps/run_study_round.py`
      writes the study's digests (the older `generate_digests.py` is not
      used by the study).
- [x] Playbook entries: `content`, `helpful`, `harmful`, `created_in`,
      `last_confirmed_in` (snapshot). The Curator only adds entries or
      updates counters (delta edits, as in ACE), never rewrites the whole
      playbook; a rating that contradicts an entry counts as harmful.
- [x] Time decay: an entry's weight is `(helpful − harmful) × 0.5^age`, where
      `age` is the number of snapshots since it was last confirmed (half-life:
      one snapshot). Entries are ordered by weight; those at or below zero are
      dropped, and the lowest go first when the budget is exceeded.
- [x] Rounds, so feedback accumulates and decay has something to act on
      (`uv run study-round A|B|C`). Every digest is written 3 times per arm;
      all rated cards of a round are the feedback for both the log and the
      playbook:
      - A: static prompt only → rate → first playbook and first log.
      - B: all four arms → rate → playbook and log updated from the same B
        ratings.
      - C (taste change in effect): all four arms → rate.
- [x] Decay ablation: the C prompt is also rendered without decay; if it
      differs, "ACE without decay" (`ace_no_decay`) runs as a fifth arm on C.
- [x] Blind rating: the reader sees one card at a time, with no arm name
      and no item key (`lib/simulated_reader.py`).
- [ ] Reader check: the user rates 30 cards blind on a web page (random
      sample across rounds and arms); report agreement with the simulated
      reader (exact, within one point, Spearman). Low agreement is reported,
      not tuned away.
- [x] Report per-arm mean rating with bootstrap CIs, per persona and round,
      the mean of each run, and the tokens of each arm and of learning the
      playbook (`uv run study-report`).
- [ ] Run rounds A, B and C once the profiles and notes are committed.
- [ ] Limitations to report: simulated reader; one author of profiles;
      three snapshots, so decay is tested on one planned change of taste.

## Phase 6 — Write-up

- [ ] Fill `docs/blog_draft_opening.md` from the artifacts only; anything
      without an artifact stays a TODO.
- [ ] Drop the dated-news storyline the data doesn't support.
- [ ] Resolve TODO(decision): what produced the playbooks.
