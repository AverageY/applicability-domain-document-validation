# E3: Cell-S audit and similarity-matched S2

n = 23 viable targets (of 37 attempted; the rest skipped — S2 not viable at the required size or a cell AUC not evaluable), fresh fits with frozen seeds (A/S/B cross-checked against cluster_vs_doc.json: 0 mismatches). 2,000-draw target bootstrap.

**Cutoff convention**: the Butina 0.4 parameter is a Tanimoto *distance* cutoff (cluster membership at distance <= 0.4, i.e. similarity >= 0.6). It is NOT a similarity cutoff of 0.4.

## (c) AD AUC by cell

| cell | pooled AUC |
|---|---|
| A | 0.671 |
| S | 0.674 |
| S2 | 0.569 |
| B | 0.608 |
| S@0.3 | 0.674 |
| S@0.5 | 0.686 |

## Deltas

| contrast | mean | 95% CI |
|---|---|---|
| S2-A | -0.102 | [-0.139, -0.064] |
| B-A | -0.063 | [-0.116, -0.010] |
| S2-B | -0.039 | [-0.082, +0.007] |
| S-A | +0.003 | [-0.039, +0.044] |

S2 drops 163% of the A→B gap.

## (a) Max-Tanimoto distributions (mean over targets)

| cell | median sim | mean IQR | share > 0.6 |
|---|---|---|---|
| A | 0.716 | [0.624, 0.792] | 0.786 |
| S | 0.731 | [0.630, 0.813] | 0.789 |
| S2 | 0.493 | [0.424, 0.528] | 0.112 |
| B | 0.493 | [0.391, 0.601] | 0.281 |
| C | 0.389 | [0.315, 0.501] | 0.136 |

## (b) S2 construction

Per target, tau tuned by bisection so the median test max-similarity of S2 training matches cell B's; same-document overlap preserved (per-target doc_overlap_frac in JSON); training refilled to the matched size n_match from dissimilar survivors.

Viable targets: ACHE, BTK, COX2, DPP4, EGFR, ERK2, FXA, GSK3B, JAK1, JAK2, JAK3, KDR, MAOA, MAPK14, MET, MTOR, PIK3CA, PIK3CB, PIK3CD, PIM1, SRC, THROMBIN, TYK2

**Verdict: FAIL**

PASS = S2 stays near A's AUC while B drops (document claim). FAIL = S2 drops to B's AUC (similarity-range/chemistry claim).


## Reading (claim rewording)

The effect is **close same-paper analogues**, not the paper label alone: holding out Butina clusters costs nothing (S ≈ A) because cluster holdout leaves close same-paper neighbors in training, while pruning close analogues at constant document overlap (S2) collapses the AD below B. The manuscript should therefore NOT claim the effect is 'beyond chemical-series identity' in general — only that it survives Butina-0.4 cluster holdout. At the granularity of individual close neighbors, the document's contribution and the neighbor's similarity are entangled (see E5b: high similarity is almost always same-paper).
