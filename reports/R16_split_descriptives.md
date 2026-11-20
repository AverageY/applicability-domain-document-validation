# R16. Split-construction descriptives

Panel of 39 targets, cut 2019, target fraction 0.2, seed 42.

| quantity | mean | median | min | max |
|---|---|---|---|---|
| Condition A test share | 20.2% | 19.6% | 13.6% (CDK4) | 33.4% (MTOR) |
| Condition B, publication withheld (pre-prune) | 25.6% | 22.4% | 20.0% (JAK3) | 50.8% (CDK9) |
| Condition B, survives into test set | 22.1% | 19.8% | 12.7% (MAOA) | 50.7% (CDK9) |
| Condition B scaffold pruning | 15.1% | 11.2% | 0.0% (BRAF) | 47.5% (TYK2) |
| Condition C scaffold pruning | 9.6% | 10.0% | 0.0% (CHK1) | 22.4% (BRAF) |
| B: >=0.7 neighbour among PRUNED | 47.1% | 47.9% | 0.0% (AKT1) | 97.2% (MTOR) |
| B: >=0.7 neighbour among KEPT | 8.1% | 5.9% | 0.0% (AURKA) | 38.0% (PIK3CD) |
| C: >=0.7 neighbour among PRUNED | 54.7% | 50.0% | 2.1% (MAOA) | 100.0% (LCK) |
| C: >=0.7 neighbour among KEPT | 4.2% | 4.0% | 0.0% (AKT1) | 10.6% (PDE5A) |

Scaffold pruning removes held-out molecules whose scaffold also appears in
training. Those molecules are far more likely to have a close training neighbour
than the ones that survive, so the pruning biases conditions B and C toward
molecules the AD cannot score well. This inflates the measured A to B drop by
an amount this table bounds but does not itself quantify.
