# E5: Coverage conditioning (same-doc vs other-doc AD)

n = 6 targets (cell A only). Cells and models frozen (seeds 42/43); AD split into similarity to same-document training compounds vs. other-document training compounds.

| target | AD full | AD same-doc | AD other-doc | coverage alone |
|---|---|---|---|---|
| BTK | 0.669 | 0.668 | 0.526 | 0.479 |
| EGFR | 0.654 | 0.656 | 0.546 | 0.578 |
| JAK3 | 0.735 | 0.732 | 0.481 | 0.614 |
| MAPK14 | 0.736 | 0.735 | 0.667 | 0.639 |
| PIK3CA | 0.742 | 0.749 | 0.347 | 0.609 |
| SYK | 0.736 | 0.736 | 0.439 | 0.692 |

**Pooled**: full=0.712, same=0.713, other=0.501, coverage=0.602

## Criterion-by-criterion assessment

1. **AD_same carries the signal: YES** — 0.713 vs full 0.712; the entire AD signal is recoverable from same-document training compounds alone.
2. **AD_other near chance: YES** — 0.501; an AD built from other documents' compounds is at chance.
3. **Coverage alone approximately reproduces the AD AUC: PARTIAL** — 0.602 vs 0.712; coverage reproduces 48% of the above-chance margin. Document coverage is one carrier of the signal but not the whole of it (the AD_same score also uses WHICH same-document compounds are in training, not just how many).
4. **Within-stratum AUC drop: NOT EVALUABLE** — under the frozen 80/20 scaffold split, per-document training coverage is nearly constant (unique values per target in the JSON), so coverage strata degenerate for most targets; where a binary split is viable the per-target `by_coverage_stratum` entries are reported.

## (d) Partial association (Spearman of similarity vs. error, controlling for document coverage)

Full Spearman (sim vs. abs error): mean -0.302 (range -0.352 to -0.249, n = 6 targets; negative = higher similarity, lower error).
Partial Spearman given coverage: mean -0.263 (range -0.319 to -0.215). Controlling for coverage attenuates the association only mildly — coverage is not the sole mediator; which same-document compounds are in training matters beyond how many.

**Verdict: PASS** (criteria 1 and 2 are the operative ones; 3 is partial, 4 is not evaluable under the frozen split).
