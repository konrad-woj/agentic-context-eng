# Plan — a study we can defend in a blog post

Two questions, each answered with held-out data, simple baselines and
reported noise:

1. **Extraction:** does automatic prompt optimization (SIMBA, GEPA, TextGrad)
   extract facts better than simple alternatives?
2. **Personalization:** does a playbook learned from a user's ratings make
   their digests better than a static prompt, and better than a hand-written
   persona note (the "skill" the blog argues against)?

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
- The token budget, the decay half-life and the hand-written notes are
  fixed before round B and never tuned on ratings.
- Nothing tuned on the old model-labeled trainset (optimized prompts,
  demos) is reused: 7 of the 72 candidates also appear in it.

## Phase 0 — Agree the label definition

- [ ] `docs/labeling_guide.md`: 3 scored fields (MATURITY with `not_tech`,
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

Arms, per persona; every learning arm gets the same token budget and the
same feedback, so they differ only in how feedback is kept:

| Arm | What is added to the static prompt |
|---|---|
| Static | nothing |
| Hand-written note | a short persona note, written before any rating |
| Raw feedback log | rated cards verbatim (title, rating, comment), newest first, cut to the budget |
| ACE playbook | bullets from an LLM Reflector + Curator, with counters and time decay |

- [ ] Wire the added context into `generate_digests.py` (today playbooks are
      never read).
- [ ] Same item pool and same card format for both personas.
- [ ] Playbook entries: `content`, `helpful`, `harmful`, `created_in`,
      `last_confirmed_in` (snapshot). The Curator only adds entries or
      updates counters (delta edits, as in ACE), never rewrites the whole
      playbook; a rating that contradicts an entry counts as harmful.
- [ ] Time decay: an entry's weight is `(helpful − harmful) × 0.5^age`, where
      `age` is the number of snapshots since it was last confirmed (half-life:
      one snapshot). Entries are ordered by weight; those at or below zero are
      dropped, and the lowest go first when the budget is exceeded.
- [ ] Rounds, so feedback accumulates and decay has something to act on:
      - A: static prompt only → rate → first playbook and first log.
      - B: all four arms → blind rating → playbook and log updated from the
        same B ratings.
      - C: all four arms → blind rating.
- [ ] Decay ablation: also build the C playbook without decay. If the two
      prompts are identical, report that; if not, add "ACE without decay" as
      a fifth arm on C.
- [ ] Blind rating: shuffled cards, arm hidden, one persona per session
      (~150–200 cards, ~3 h).
- [ ] Report per-arm mean rating with CIs; disclose who rated.
- [ ] Limitation to report: with three snapshots, decay acts over one step
      only, so this tests whether it does harm more than whether it helps
      under long-term preference drift.

## Phase 6 — Write-up

- [ ] Fill `docs/blog_draft_opening.md` from the artifacts only; anything
      without an artifact stays a TODO.
- [ ] Drop the dated-news storyline the data doesn't support.
- [ ] Resolve TODO(decision): what produced the playbooks.
