# Evaluation

## Datasets

1. **RAGTruth subset** (public benchmark; verify terms/format in Week 2).
   Convert word-level annotations to sentence-level labels.
2. **Self-labelled set**: 30–50 questions on the student's own course material.
   The small LLM naturally produces hallucinated answers, which are labelled.

## Labelling rules (fixed before labelling starts)

- A sentence is **supported** only if its meaning is found in, or directly inferred
  from, the retrieved passages.
- A sentence true in the real world but absent from the passages is **unsupported**
  (we measure faithfulness to sources, not world truth).
- Borderline cases are recorded in the `note` column and discussed in error analysis.

## Protocol

- Split the self-labelled set into **validation** (threshold tuning) and **test**
  (final numbers). Never tune on the test split.
- Record model, parameters, dataset and date for every experiment
  (`eval/results/results.csv` does this automatically).
- A sentence is predicted `unsupported` when its NLI entailment score is **below** the
  threshold, or when the judge answers NO (or fails to answer; such cases are counted in
  `n_errors` so they cannot hide).
- Dataset format and command-line options: see `docs/api.md` (Eval) and
  `eval/label_template.csv`. The `split` column marks each row `val` or `test`; run the
  threshold search with `--split val` and report final numbers with `--split test`.

## Metrics

Precision, recall, F1 (unsupported = positive class), confusion counts (tp/fp/fn/tn),
AUROC when scores exist, mean per-sentence latency. AUROC is computed from
`1 - P(supported)` so that a higher score means "more likely unsupported", matching the
positive class (this was inverted before 2026-11-04; see `decisions.md`). Plus manual error analysis of false positives and false
negatives, grouped by failure type (e.g. paraphrase mismatch, multi-hop inference,
judge format failure).
