"""Metrics for regression, ranking and classification."""
from __future__ import annotations

import numpy as np
from rdkit.ML.Scoring import Scoring
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             matthews_corrcoef, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "n": int(len(y_true)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson": float(pearsonr(y_true, y_pred)[0]),
        "spearman": float(spearmanr(y_true, y_pred)[0]),
    }


def bedroc(y_true, y_score, alpha: float = 20.0) -> float:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    order = np.argsort(-y_score)
    arr = np.column_stack([y_score[order], y_true[order]]).astype(float)
    return float(Scoring.CalcBEDROC(arr, 1, alpha))


def enrichment_factors(y_true, y_score, fractions=(0.01, 0.05, 0.10, 0.20)) -> dict:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    n_act = int(y_true.sum())
    if n_act == 0:
        return {f: float("nan") for f in fractions}
    order = np.argsort(-y_score)
    out = {}
    for f in fractions:
        k = max(1, int(round(f * n)))
        hits = int(y_true[order[:k]].sum())
        out[f"EF_{int(f * 100)}pct"] = float((hits / k) / (n_act / n))
    return out


def classification_metrics(y_true, y_score, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    out = {
        "n": int(len(y_true)),
        "n_active": int(y_true.sum()),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "bedroc": bedroc(y_true, y_score),
    }
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
        out["brier"] = float(brier_score_loss(y_true, np.clip(y_score, 0, 1)))
    out.update(enrichment_factors(y_true, y_score))
    return out


def ranking_metrics(y_true, y_score, threshold: float) -> dict:
    """Ranking + threshold metrics for a continuous score (e.g. predicted pIC50)."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    out = {
        "n": int(len(y_true)),
        "n_active": int(y_true.sum()),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "bedroc": bedroc(y_true, y_score),
    }
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
    out.update(enrichment_factors(y_true, y_score))
    return out


def bootstrap_ci(y_true, y_score, metric_fn, n_boot: int = 1000, seed: int = 42,
                 alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            vals.append(metric_fn(y_true[idx], y_score[idx]))
        except Exception:  # noqa: BLE001
            continue
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))
