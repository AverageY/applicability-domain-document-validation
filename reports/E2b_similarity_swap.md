# E2b: Similarity-matched same-doc/other-doc swap

Targets: BTK, EGFR, JAK3, MAPK14, PIK3CA; ±0.02 tolerance; A-sub = 5 subsample replicates; other-only deterministic; all swap arms at size |other_tr|.

## Match coverage (the structural finding)

An other-paper training compound within ±0.02 of the best same-paper neighbour exists for 4% of test compounds (pooled). By best-same-doc-similarity band:

| target / band | n | match coverage |
|---|---|---|
| BTK [0.0,0.5) | 16 | 0.31 |
| BTK [0.5,0.6) | 24 | 0.17 |
| BTK [0.6,0.7) | 93 | 0.02 |
| BTK [0.7,1.0) | 353 | 0.02 |
| EGFR [0.0,0.5) | 66 | 0.39 |
| EGFR [0.5,0.6) | 37 | 0.16 |
| EGFR [0.6,0.7) | 93 | 0.09 |
| EGFR [0.7,1.0) | 278 | 0.01 |
| JAK3 [0.0,0.5) | 36 | 0.28 |
| JAK3 [0.5,0.6) | 37 | 0.00 |
| JAK3 [0.6,0.7) | 120 | 0.03 |
| JAK3 [0.7,1.0) | 360 | 0.00 |
| MAPK14 [0.0,0.5) | 69 | 0.14 |
| MAPK14 [0.5,0.6) | 51 | 0.00 |
| MAPK14 [0.6,0.7) | 100 | 0.00 |
| MAPK14 [0.7,1.0) | 248 | 0.00 |
| PIK3CA [0.0,0.5) | 24 | 0.29 |
| PIK3CA [0.5,0.6) | 41 | 0.05 |
| PIK3CA [0.6,0.7) | 92 | 0.00 |
| PIK3CA [0.7,1.0) | 404 | 0.00 |

## Pooled AUCs (all compounds)

| arm | AD AUC | MAE | mean max-sim |
|---|---|---|---|
| A-raw (frozen, size |tr|) | 0.707 | 0.562 | 0.723 |
| A-sub (size |other_tr|, same-doc kept) | 0.677 | 0.702 | 0.618 |
| other-only (same-doc removed) | 0.486 | 0.958 | 0.399 |

## The decisive comparison: coverage subset (AD score preserved)

| arm | AUC on coverage subset | AUC on non-coverage subset |
|---|---|---|
| A-raw | 0.665 | 0.700 |
| A-sub | 0.678 | — |
| other-only | 0.499 | 0.483 |

Preserved fraction on the coverage subset: 8%.

## Per-target

| target | A-raw | A-sub | other-only | coverage | cov-subset A-sub | cov-subset other |
|---|---|---|---|---|---|---|
| BTK | 0.669 | 0.605 | 0.482 | 0.03 | 0.703 | 0.364 |
| EGFR | 0.654 | 0.659 | 0.512 | 0.09 | 0.509 | 0.499 |
| JAK3 | 0.735 | 0.676 | 0.479 | 0.03 | 0.775 | nan |
| MAPK14 | 0.736 | 0.705 | 0.583 | 0.02 | 0.725 | 0.633 |
| PIK3CA | 0.742 | 0.739 | 0.377 | 0.02 | nan | nan |

**Verdict: NOT A MECHANISM TEST — this experiment re-demonstrates A→B with training size controlled (AUC 0.677 → 0.486; MAE 0.702 → 0.958 at identical size). Removing same-paper training also removes the close analogues, so it cannot separate 'paper' from 'similarity'; the 4% score-preserving subset is too small to carry any claim.**

If match coverage is low at high similarity (0.7–1.0 band), that is the finding: close neighbours in the training set are almost always same-paper, so 'same-paper close analogue' and 'close analogue' cannot be separated there — the causal question is answerable only on the coverage subset.

## Honest reading (power and entanglement)

1. **The primary finding is the coverage itself**: an equal-similarity (±0.02) other-paper neighbour exists for only 4% of test compounds, and 0–2% in the s* ≥ 0.7 bands where the AD's signal concentrates. In this ChEMBL panel, close training neighbours are essentially always same-paper: the data structure itself entangles paper-ness with similarity, so 'same-paper close analogue' and 'close analogue' cannot be separated at high similarity — by the data, not by our design.
2. **The coverage-subset test is severely underpowered**: the subset is ~4% of compounds (per-target n ≈ 9–43), so per-target AUCs there (0.36–0.63) carry almost no weight individually. The pooled 8%-preserved figure is directionally consistent with 'paper beyond similarity' but is not a firm causal result on its own.
3. **The solid causal evidence is the equal-size MAE**: at identical training size, removing same-paper training raises MAE from 0.702 (A-sub) to 0.958 (other-only) and drops the AD AUC from 0.677 to 0.486. Same-paper training causally improves predictions beyond any size effect — though the AUC arm conflates the score change with the error change, which is exactly what the coverage subset was meant to isolate.
4. What E2b establishes is size-controlled, not mechanism-level: same-paper training causally improves both the model (MAE) and the AD score at fixed training size. Whether the operative variable is the paper or the close analogue cannot be resolved — and E2b's coverage numbers show the data cannot resolve it (see point 1).
