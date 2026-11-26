# E3: Cell-S audit and similarity-matched S2

n = 33 targets, fresh fits with frozen seeds (A/S/B cross-checked against cluster_vs_doc.json: 0 mismatches). 2,000-draw target bootstrap.

**Cutoff convention**: the Butina 0.4 parameter is a Tanimoto *distance* cutoff (cluster membership at distance <= 0.4, i.e. similarity >= 0.6). It is NOT a similarity cutoff of 0.4.

## (c) AD AUC by cell

| cell | pooled AUC |
|---|---|
| A | 0.670 |
| S | 0.613 |
| S2 | 0.587 |
| B | 0.573 |
| S@0.3 | 0.649 |
| S@0.5 | 0.598 |

## Deltas

| contrast | mean | 95% CI |
|---|---|---|
| S2-A | -0.083 | [-0.122, -0.043] |
| B-A | -0.097 | [-0.148, -0.049] |
| S2-B | +0.014 | [-0.034, +0.064] |
| S-A | -0.056 | [-0.096, -0.020] |

S2 drops 85% of the A→B gap.

## (a) Max-Tanimoto distributions (mean over targets)

| cell | median sim | mean IQR | share > 0.6 |
|---|---|---|---|
| A | 0.710 | [0.614, 0.786] | 0.774 |
| S | 0.551 | [0.471, 0.630] | 0.357 |
| S2 | 0.449 | [0.389, 0.499] | 0.097 |
| B | 0.455 | [0.360, 0.560] | 0.235 |
| C | 0.376 | [0.305, 0.476] | 0.122 |

## (b) S2 construction

Per target, tau tuned by bisection so the median test max-similarity of S2's training matches cell B's; same-document overlap preserved (per-target `doc_overlap_frac` in JSON); training refilled to the matched size n_match from dissimilar survivors.

**Verdict: FAIL**

PASS = S2 stays near A's AUC while B drops (document claim). FAIL = S2 drops to B's AUC (similarity-range/chemistry claim).
