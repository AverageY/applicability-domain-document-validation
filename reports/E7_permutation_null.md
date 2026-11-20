# E7b: Permutation null for below-chance audit

n = 117 target-cells, 500 document-block permutations, BH-FDR.

- Cells with AUC < 0.45: **20**
- Expected by chance: **20.4** (sum of per-cell P(null AUC < 0.45))
- Surviving FDR < 0.05: **4**

**Headline: the observed count of below-0.45 cells matches the chance expectation** — there is no excess of below-chance cells once the null respects document structure.

**FXa decision** (per the pre-set rule 'drop FXa unless it survives FDR'): FXA unseen-future has AUC 0.339 and does NOT survive FDR — dropped as a contribution. Verification (2026-11-20): the reported p_fdr = 0.057 is a low-tail 500-permutation draw (independent RNG: 0.132; deep 50,000-perm null: two-sided p = 0.027, unadjusted). Every estimate exceeds 0.05 after FDR, so the decision is safe, but the margin must not be described as near-significant.

Note on the null: for many cells the document-block permutation null itself sits below 0.5 (within-document label permutation is not exchangeable with the observed within-document score-error structure) — however, this shift is probably a property of block-permuting few documents per cell (within-document label shuffling does not reproduce the observed within-document score-error arrangement), and we do NOT treat it as independent evidence for document structure. The four FDR survivors are cells where the observed AUC is extreme relative to (an already shifted) null; they are not evidence of a molecular below-chance effect.
| cell | AUC | null 95% CI | p (FDR) |
|---|---|---|---|
| AURKA_unseen_same | 0.354 | [0.462, 0.549] | 0.0000 |
| CDK4_unseen_future | 0.341 | [0.278, 0.329] | 0.0000 |
| CDK9_unseen_same | 0.363 | [0.446, 0.549] | 0.0000 |
| THROMBIN_unseen_future | 0.350 | [0.362, 0.415] | 0.0000 |
