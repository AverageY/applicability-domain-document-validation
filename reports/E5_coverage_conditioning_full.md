# E5: Coverage conditioning (same-doc vs other-doc AD)

n = 39 targets (cell A only). Cells and models frozen (seeds 42/43); AD split into similarity to same-document training compounds vs. other-document training compounds.

| target | AD full | AD same-doc | AD other-doc | coverage alone |
|---|---|---|---|---|
| ABL1 | 0.653 | 0.670 | 0.628 | 0.573 |
| ACHE | 0.701 | 0.700 | 0.607 | 0.619 |
| AKT1 | 0.558 | 0.558 | 0.260 | 0.683 |
| ALOX5 | 0.727 | 0.734 | 0.415 | 0.763 |
| AURKA | 0.519 | 0.511 | 0.566 | 0.572 |
| BRAF | 0.501 | 0.500 | 0.507 | 0.499 |
| BTK | 0.669 | 0.668 | 0.526 | 0.479 |
| CDK4 | 0.669 | 0.666 | 0.792 | 0.622 |
| CDK9 | 0.635 | 0.635 | 0.421 | 0.626 |
| CHK1 | 0.635 | 0.635 | 0.422 | 0.662 |
| COX2 | 0.607 | 0.609 | 0.445 | 0.633 |
| DPP4 | 0.560 | 0.556 | 0.463 | 0.436 |
| EGFR | 0.654 | 0.656 | 0.546 | 0.578 |
| ERALPHA | 0.618 | 0.637 | 0.591 | 0.563 |
| ERK2 | 0.621 | 0.620 | 0.533 | 0.581 |
| FGFR1 | 0.787 | 0.787 | 0.602 | 0.557 |
| FXA | 0.579 | 0.554 | 0.343 | 0.447 |
| GR | 0.784 | 0.778 | 0.635 | 0.531 |
| GSK3B | 0.637 | 0.633 | 0.619 | 0.485 |
| IGF1R | 0.848 | 0.846 | 0.643 | 0.787 |
| JAK1 | 0.714 | 0.715 | 0.477 | 0.526 |
| JAK2 | 0.600 | 0.600 | 0.491 | 0.534 |
| JAK3 | 0.735 | 0.732 | 0.481 | 0.614 |
| KDR | 0.661 | 0.664 | 0.531 | 0.554 |
| LCK | 0.685 | 0.678 | 0.472 | 0.647 |
| MAOA | 0.643 | 0.639 | 0.606 | 0.561 |
| MAPK14 | 0.736 | 0.735 | 0.667 | 0.639 |
| MET | 0.738 | 0.746 | 0.589 | 0.498 |
| MTOR | 0.618 | 0.618 | 0.356 | 0.485 |
| PDE5A | 0.607 | 0.606 | 0.544 | 0.537 |
| PIK3CA | 0.742 | 0.749 | 0.347 | 0.609 |
| PIK3CB | 0.725 | 0.744 | 0.464 | 0.622 |
| PIK3CD | 0.676 | 0.683 | 0.525 | 0.599 |
| PIM1 | 0.761 | 0.760 | 0.654 | 0.501 |
| ROCK1 | 0.525 | 0.525 | 0.590 | 0.405 |
| SRC | 0.636 | 0.632 | 0.513 | 0.728 |
| SYK | 0.736 | 0.736 | 0.439 | 0.692 |
| THROMBIN | 0.709 | 0.710 | 0.621 | 0.507 |
| TYK2 | 0.673 | 0.696 | 0.463 | 0.524 |

**Pooled**: full=0.664, same=0.665, other=0.523, coverage=0.576

## Criterion-by-criterion assessment

1. **AD_same carries the signal: YES** — 0.665 vs full 0.664; the entire AD signal is recoverable from same-document training compounds alone.
2. **AD_other near chance: YES** — 0.523; an AD built from other documents' compounds is at chance.
3. **Coverage alone approximately reproduces the AD AUC: PARTIAL** — 0.576 vs 0.664; coverage reproduces 47% of the above-chance margin. Document coverage is one carrier of the signal but not the whole of it (the AD_same score also uses WHICH same-document compounds are in training, not just how many).
4. **Within-stratum AUC drop: NOT EVALUABLE** — under the frozen 80/20 scaffold split, per-document training coverage is nearly constant (unique values per target in the JSON), so coverage strata degenerate for most targets; where a binary split is viable the per-target `by_coverage_stratum` entries are reported.

## (d) Partial association (Spearman of similarity vs. error, controlling for document coverage)

Full Spearman (sim vs. abs error): mean -0.228 (range -0.430 to +0.033, n = 39 targets; negative = higher similarity, lower error).
Partial Spearman given coverage: mean -0.196 (range -0.359 to +0.047). Controlling for coverage attenuates the association only mildly — coverage is not the sole mediator; which same-document compounds are in training matters beyond how many.

**Verdict: PASS** (criteria 1 and 2 are the operative ones; 3 is partial, 4 is not evaluable under the frozen split).
