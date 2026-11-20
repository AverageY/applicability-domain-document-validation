# A/B test — IC50-only vs pooled (IC50 > Kd > Ki)

- test compounds: **3,193**
- IC50-only training compounds: **9,727**
- pooled training compounds: **10,845** (+1,118)

## Regression (predicting pIC50 on the common test set)

| model | metrics |
|---|---|
| IC50-only | n=3193 | rmse=0.701 | mae=0.521 | r2=0.637 | pearson=0.799 | spearman=0.803 |
| pooled | n=3193 | rmse=0.728 | mae=0.548 | r2=0.608 | pearson=0.782 | spearman=0.786 |

## Classification (n=2,289, active>7 vs inactive<6)

| model | metrics |
|---|---|
| regressor IC50-only | n=2289 | roc_auc=0.952 | pr_auc=0.991 | mcc=0.616 | bedroc=1.000 | EF_1pct=1.153 | EF_5pct=1.153 | EF_10pct=1.153 |
| regressor pooled | n=2289 | roc_auc=0.942 | pr_auc=0.989 | mcc=0.557 | bedroc=1.000 | EF_1pct=1.153 | EF_5pct=1.153 | EF_10pct=1.153 |
| classifier IC50-only | n=2289 | roc_auc=0.947 | pr_auc=0.989 | mcc=0.739 | bedroc=0.998 | EF_1pct=1.153 | EF_5pct=1.153 | EF_10pct=1.153 |
| classifier pooled | n=2289 | roc_auc=0.936 | pr_auc=0.988 | mcc=0.681 | bedroc=0.999 | EF_1pct=1.153 | EF_5pct=1.153 | EF_10pct=1.153 |
