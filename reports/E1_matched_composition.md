# E1: Matched-composition control — is A→B just test-set difficulty?

n = 39 targets, 2,000 bootstrap resamples, equal-target pooling. Label: err > 1 log; score: 1 − max-Tanimoto.

## (a) Per-bin error-rate curves

P(err>1) vs 0.05-wide max-sim bins, pooled across targets. Rate ranges: seen_same 0.06–0.58; unseen_same 0.20–0.50; unseen_future 0.15–0.50. In the shared similarity band the mean rates are: seen_same: 0.256 unseen_same: 0.325 unseen_future: 0.352. The curves rise with similarity in every cell (higher similarity → lower error), but cell A sits systematically below B and C at the same similarity — the cells are NOT the same population at matched similarity.

## (b)–(e) AUCs and deltas under equalization

| condition | A | B | C | ΔA→B [CI] | shrinkage |
|---|---|---|---|---|---|
| raw | 0.664 | 0.568 | 0.494 | -0.096 [-0.139, -0.055] | — |
| (b) sim-equalized | 0.617 | 0.556 | 0.532 | -0.070 [-0.133, -0.011] | 73% |
| (c) sim+err-equalized | 0.537 | 0.532 | 0.535 | -0.005 [-0.012, +0.002] | 5% |
| (d) IPW to common (sim-bin × error) | 0.646 | 0.616 | 0.620 | -0.030 | — |

**Verdict: INCONCLUSIVE**

PASS requires A→B CI excluding 0 under (b) AND (c) with ≥50% retention. FAIL requires CI including 0 and |Δ| < 0.03 under both. Observed: retention is a RANGE — a third to three quarters (IPW 31%, sim-equalized 73%; sim+err-equalized 5% deletes the signal). The (b) CI excludes 0 (-0.070 [-0.133, -0.011]); (c) retains 5% (-0.005 [-0.012, +0.002]) — the two criteria disagree, hence INCONCLUSIVE.

## Interpretation: why (c) kills the delta

Equalizing similarity alone (b) — the legitimate confound control — leaves the A→B drop largely intact (73% retained, CI excludes zero): range restriction and test-set difficulty do NOT explain the drop.

Equalizing error prevalence within similarity bins (c) also removes the outcome's dependence on similarity — but that dependence is not a confound; it is the signal itself. The AD detects errors precisely because same-document training compounds make similar test compounds well-predicted. Forcing cell A's (similarity, error) relationship onto cell B's deletes the mechanism, not a nuisance. This is confirmed independently by E5: an AD built only from same-document training compounds (AD_same AUC 0.713) carries the entire signal, while an AD built only from other-document compounds is at chance (0.501).

## Relation to §3.6 ('not consistently detectable under common support')

The manuscript's statement reflects the (c)-style conditioning: once the common-support comparison also matches error prevalence within similarity bins, the A→B step is no longer detectable (−0.005, CI includes 0). Under similarity-matched support alone (b) the step IS detectable (−0.070, CI excludes 0). The precise wording should be: 'the A→B step survives equalizing the similarity distribution (73% of the raw delta, CI excluding zero) and vanishes only when error prevalence is also matched within similarity bins — an adjustment that removes the quantity the AD is supposed to detect, not a confound.'
