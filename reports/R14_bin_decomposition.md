# R14. Bin-level decomposition of the A->B AD drop

Binned pooled AUC: A = 0.667, B = 0.557, drop = 0.110.

| counterfactual | what is substituted | AUC | share of drop |
|---|---|---|---|
| range restriction | B's similarity distribution, A's error curve | 0.603 | 58% |
| error-floor elevation | A's similarity distribution, B's error curve | 0.605 | 56% |

The two shares are single-factor counterfactuals, not a partition. They
sum to more than 100% because the factors interact.

| bin | n (A) | n (B) | error rate A | error rate B | B/A |
|---|---|---|---|---|---|
| below 0.5 | 1241 | 8121 | 0.357 | 0.400 | 1.12 |
| 0.5–0.6 | 1191 | 2776 | 0.248 | 0.423 | 1.71 |
| 0.6–0.7 | 2694 | 2015 | 0.198 | 0.264 | 1.33 |
| 0.7–0.8 | 4861 | 903 | 0.114 | 0.212 | 1.85 |
| 0.8–0.9 | 2477 | 244 | 0.079 | 0.205 | 2.60 |
| 0.9–1.0 | 947 | 36 | 0.068 | 0.139 | 2.06 |
