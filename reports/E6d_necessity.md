# E6d: Necessity test — document-centered labels in cell A

n = 39 targets; one deterministic fit each; document means computed from the TRAINING side only. centering removes BOTH inter-lab offset noise and genuine document-level potency structure; 'necessary' therefore refers to document-level label structure in general, not to noise alone. Test-doc means are taken from the TRAINING side only (no test-side information).

| statistic | pooled value |
|---|---|
| raw cell-A AUC | 0.664 |
| document-centered AUC | 0.718 |
| same-doc AD AUC (centered) | 0.725 |
| other-doc AD AUC (centered) | 0.512 |
| error prevalence raw / centered | 0.167 / 0.217 |

Retention of the above-chance margin: **133%** (0.718 vs raw 0.664).

**Verdict: NOT NECESSARY — the AD signal survives removal of document-level label structure (retention 133%). The cell-A signal is carried by same-paper chemical coverage, not by document-level label offsets; E6c's offsets are sufficient but not necessary.**

Pre-set thresholds: < 40% retention = necessary; > 70% = not necessary; between = partial. Together with E6c (sufficiency) and E6b (cross-document labels), this fixes the status of the label-noise account: sufficient (E6c), and necessary or not per this experiment.


## Verification note (2026-11-20)

Independent recomputation on 8 targets matched every per-target value exactly. Caveat: test documents with no training-side mean are left uncentered (centered fraction of test: 0.82–0.99 by target; e.g. MAPK14 0.82, EGFR 0.88), so the test is a mixture of centered and raw labels. The 8-target refit gives retention 113% (that subset has a higher raw AUC, 0.693 vs panel 0.664); the full-panel 133% follows from per-target values that matched exactly on all 8 independently refit targets.
