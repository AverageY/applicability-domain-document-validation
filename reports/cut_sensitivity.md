# Temporal-cut sensitivity (AD headline, LGBM, equal-target pooling)

Each difference is the later condition minus the earlier one. In `cut_sensitivity.json`, a key named x_minus_y therefore holds y minus x.

| cut | n targets | A: seen | B: unseen-same | C: future | Δ B−A [CI] | Δ C−B [CI] | Δ C−A [CI] |
|---|---|---|---|---|---|---|---|
| 2020 | 37 | 0.666 | 0.568 | 0.496 | [-0.139, -0.055] | [-0.120, -0.026] | [-0.212, -0.129] |
| 2021 | 37 | 0.646 | 0.576 | 0.519 | [-0.105, -0.033] | [-0.105, -0.008] | [-0.163, -0.092] |
| 2022 | 34 | 0.655 | 0.593 | 0.545 | [-0.087, -0.036] | [-0.098, +0.006] | [-0.155, -0.067] |
| 2023 | 25 | 0.672 | 0.586 | 0.560 | [-0.139, -0.028] | [-0.079, +0.022] | [-0.169, -0.060] |
| 2024 | 9 | 0.662 | 0.560 | 0.580 | [-0.181, -0.033] | [-0.088, +0.132] | [-0.178, -0.007] |
| 2025 | 0 | — | — | — | — | — | — |
