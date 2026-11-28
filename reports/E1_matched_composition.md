# E1: Matched-composition control — is A→B just test-set difficulty?

n = 39 targets, 2,000 bootstrap resamples, equal-target pooling. Label: err > 1 log; score: 1 − max-Tanimoto.

## (a) Per-bin error-rate curves

P(err>1) vs 0.05-wide max-sim bins, pooled across targets. Rate ranges: seen_same 0.06–0.58; unseen_same 0.20–0.50; unseen_future 0.15–0.50. In the shared similarity band the mean rates are: seen_same: 0.256 unseen_same: 0.325 unseen_future: 0.352. The curves rise with similarity in every cell (higher similarity → lower error), but cell A sits systematically below B and C at the same similarity — the cells are NOT the same population at matched similarity.

## (b)–(e) AUCs and deltas under equalization

| condition | A | B | C | ΔA→B [CI] | shrinkage |
|---|---|---|---|---|---|
| raw | 0.664 | 0.568 | 0.494 | -0.096 [-0.139, -0.055] | — |
| (b) sim-equalized | 0.620 | 0.553 | 0.552 | -0.050 [-0.115, +0.012] | 52% |
| (c) sim+err-equalized | 0.535 | 0.535 | 0.535 | +0.000 [-0.005, +0.006] | 0% |
| (d) IPW to common (sim-bin × error) | 0.646 | 0.616 | 0.620 | -0.030 | — |

**Verdict: INCONCLUSIVE**

PASS requires the A to B interval to exclude 0 under (b) AND (c) with at least 50% retention. FAIL requires an interval that includes 0 and |difference| < 0.03 under both. The shares in the table divide by the raw drop on all targets, although (b) and (c) can score fewer targets.

## How to read rows (b) and (c)

Each of these rows comes from ONE random draw of molecules, with the targets taken in alphabetical order. Another seed or another order gives other values, and the interval of (b) can then fall on the other side of zero. These two rows are not results to quote. R45_matching_draws.py repeats both matches many times, and the paper uses its results.
