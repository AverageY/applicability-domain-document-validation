# E2b: Similarity-matched same-doc/other-doc swap

Targets: ACHE, BTK, COX2, DPP4, EGFR, ERALPHA, GR, GSK3B, JAK2, JAK3, KDR, MAOA, MAPK14, MET, PIK3CA, PIK3CB, PIK3CD, SRC; ±0.02 tolerance; A-sub = 5 subsample replicates; other-only deterministic; all swap arms at size |other_tr|.

## Match coverage (the structural finding)

An other-paper training compound within ±0.02 of the best same-paper neighbour exists for 8% of test compounds (pooled). By best-same-doc-similarity band:

| target / band | n | match coverage |
|---|---|---|
| ACHE [0.0,0.5) | 84 | 0.43 |
| ACHE [0.5,0.6) | 73 | 0.11 |
| ACHE [0.6,0.7) | 93 | 0.14 |
| ACHE [0.7,1.0) | 204 | 0.00 |
| BTK [0.0,0.5) | 16 | 0.31 |
| BTK [0.5,0.6) | 24 | 0.17 |
| BTK [0.6,0.7) | 93 | 0.02 |
| BTK [0.7,1.0) | 353 | 0.02 |
| COX2 [0.0,0.5) | 149 | 0.45 |
| COX2 [0.5,0.6) | 65 | 0.08 |
| COX2 [0.6,0.7) | 73 | 0.03 |
| COX2 [0.7,1.0) | 77 | 0.00 |
| DPP4 [0.0,0.5) | 46 | 0.28 |
| DPP4 [0.5,0.6) | 57 | 0.12 |
| DPP4 [0.6,0.7) | 109 | 0.05 |
| DPP4 [0.7,1.0) | 154 | 0.01 |
| EGFR [0.0,0.5) | 66 | 0.39 |
| EGFR [0.5,0.6) | 37 | 0.16 |
| EGFR [0.6,0.7) | 93 | 0.09 |
| EGFR [0.7,1.0) | 278 | 0.01 |
| ERALPHA [0.0,0.5) | 73 | 0.49 |
| ERALPHA [0.5,0.6) | 24 | 0.17 |
| ERALPHA [0.6,0.7) | 29 | 0.10 |
| ERALPHA [0.7,1.0) | 56 | 0.07 |
| GR [0.6,0.7) | 16 | 0.00 |
| GR [0.7,1.0) | 71 | 0.06 |
| GSK3B [0.0,0.5) | 63 | 0.27 |
| GSK3B [0.5,0.6) | 41 | 0.20 |
| GSK3B [0.6,0.7) | 56 | 0.04 |
| GSK3B [0.7,1.0) | 108 | 0.02 |
| JAK2 [0.0,0.5) | 17 | 0.18 |
| JAK2 [0.5,0.6) | 60 | 0.02 |
| JAK2 [0.6,0.7) | 195 | 0.00 |
| JAK2 [0.7,1.0) | 587 | 0.00 |
| JAK3 [0.0,0.5) | 36 | 0.28 |
| JAK3 [0.5,0.6) | 37 | 0.00 |
| JAK3 [0.6,0.7) | 120 | 0.03 |
| JAK3 [0.7,1.0) | 360 | 0.00 |
| KDR [0.0,0.5) | 83 | 0.30 |
| KDR [0.5,0.6) | 75 | 0.15 |
| KDR [0.6,0.7) | 169 | 0.04 |
| KDR [0.7,1.0) | 507 | 0.00 |
| MAOA [0.0,0.5) | 101 | 0.29 |
| MAOA [0.5,0.6) | 38 | 0.00 |
| MAOA [0.6,0.7) | 39 | 0.03 |
| MAOA [0.7,1.0) | 59 | 0.00 |
| MAPK14 [0.0,0.5) | 69 | 0.14 |
| MAPK14 [0.5,0.6) | 51 | 0.00 |
| MAPK14 [0.6,0.7) | 100 | 0.00 |
| MAPK14 [0.7,1.0) | 248 | 0.00 |
| MET [0.0,0.5) | 25 | 0.60 |
| MET [0.5,0.6) | 38 | 0.08 |
| MET [0.6,0.7) | 82 | 0.04 |
| MET [0.7,1.0) | 290 | 0.02 |
| PIK3CA [0.0,0.5) | 24 | 0.29 |
| PIK3CA [0.5,0.6) | 41 | 0.05 |
| PIK3CA [0.6,0.7) | 92 | 0.00 |
| PIK3CA [0.7,1.0) | 404 | 0.00 |
| PIK3CB [0.0,0.5) | 33 | 0.09 |
| PIK3CB [0.5,0.6) | 13 | 0.23 |
| PIK3CB [0.6,0.7) | 31 | 0.16 |
| PIK3CB [0.7,1.0) | 98 | 0.04 |
| PIK3CD [0.0,0.5) | 17 | 0.29 |
| PIK3CD [0.5,0.6) | 66 | 0.11 |
| PIK3CD [0.6,0.7) | 132 | 0.02 |
| PIK3CD [0.7,1.0) | 571 | 0.00 |
| SRC [0.0,0.5) | 23 | 0.61 |
| SRC [0.6,0.7) | 38 | 0.03 |
| SRC [0.7,1.0) | 86 | 0.00 |

## Pooled AUCs (all compounds)

| arm | AD AUC | MAE | mean max-sim |
|---|---|---|---|
| A-raw (frozen, size |tr|) | 0.673 | 0.559 | 0.689 |
| A-sub (size |other_tr|, same-doc kept) | 0.658 | 0.676 | 0.602 |
| other-only (same-doc removed) | 0.540 | 0.915 | 0.400 |

## The decisive comparison: coverage subset (AD score preserved)

| arm | AUC on coverage subset | AUC on non-coverage subset |
|---|---|---|
| A-raw | 0.607 | 0.659 |
| A-sub | 0.620 | — |
| other-only | 0.594 | 0.525 |

Preserved fraction on the coverage subset: 72%.

## Per-target

| target | A-raw | A-sub | other-only | coverage | cov-subset A-sub | cov-subset other |
|---|---|---|---|---|---|---|
| ACHE | 0.701 | 0.666 | 0.528 | 0.11 | 0.582 | 0.689 |
| BTK | 0.669 | 0.605 | 0.482 | 0.03 | 0.703 | 0.364 |
| COX2 | 0.607 | 0.564 | 0.524 | 0.20 | 0.583 | 0.668 |
| DPP4 | 0.560 | 0.580 | 0.590 | 0.07 | 0.326 | nan |
| EGFR | 0.654 | 0.659 | 0.512 | 0.09 | 0.509 | 0.499 |
| ERALPHA | 0.618 | 0.638 | 0.616 | 0.25 | 0.599 | 0.706 |
| GR | 0.784 | 0.666 | 0.549 | 0.10 | nan | nan |
| GSK3B | 0.637 | 0.649 | 0.538 | 0.11 | 0.801 | 0.768 |
| JAK2 | 0.600 | 0.623 | 0.574 | 0.01 | nan | nan |
| JAK3 | 0.735 | 0.676 | 0.479 | 0.03 | 0.775 | nan |
| KDR | 0.661 | 0.659 | 0.583 | 0.05 | 0.602 | 0.547 |
| MAOA | 0.643 | 0.641 | 0.512 | 0.12 | 0.520 | 0.516 |
| MAPK14 | 0.736 | 0.705 | 0.583 | 0.02 | 0.725 | 0.633 |
| MET | 0.738 | 0.671 | 0.635 | 0.06 | 0.614 | 0.314 |
| PIK3CA | 0.742 | 0.739 | 0.377 | 0.02 | nan | nan |
| PIK3CB | 0.725 | 0.753 | 0.551 | 0.09 | nan | nan |
| PIK3CD | 0.676 | 0.672 | 0.512 | 0.02 | 0.700 | 0.683 |
| SRC | 0.636 | 0.674 | 0.584 | 0.10 | 0.648 | 0.741 |

**Verdict: PASS (similarity operative): on the score-preserving coverage subset, removing same-paper training costs little — equal-similarity other-paper neighbours do the same job.**

If match coverage is low at high similarity (0.7–1.0 band), that is the finding: close neighbours in the training set are almost always same-paper, so 'same-paper close analogue' and 'close analogue' cannot be separated there — the causal question is answerable only on the coverage subset.
