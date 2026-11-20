"""LightGBM model wrappers with early stopping."""
from __future__ import annotations

import numpy as np

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except Exception:  # noqa: BLE001
    HAS_LIGHTGBM = False
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


REG_PARAMS = dict(
    n_estimators=3000, learning_rate=0.03, num_leaves=31, max_depth=-1,
    min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
    reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1,
)
CLF_PARAMS = dict(
    n_estimators=3000, learning_rate=0.03, num_leaves=31, max_depth=-1,
    min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
    reg_lambda=1.0, class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1,
)


def fit_regressor(Xtr, ytr, Xval=None, yval=None, params: dict | None = None):
    p = dict(REG_PARAMS, **(params or {}))
    if HAS_LIGHTGBM:
        model = lgb.LGBMRegressor(**p)
        callbacks = [lgb.log_evaluation(0)]
        if Xval is not None:
            callbacks.append(lgb.early_stopping(100, verbose=False))
        model.fit(Xtr, ytr, eval_set=[(Xval, yval)] if Xval is not None else None,
                  eval_metric="rmse", callbacks=callbacks)
    else:
        model = HistGradientBoostingRegressor(max_iter=1000, learning_rate=0.05,
                                              random_state=42)
        model.fit(Xtr, ytr)
    return model


def fit_classifier(Xtr, ytr, Xval=None, yval=None, params: dict | None = None):
    p = dict(CLF_PARAMS, **(params or {}))
    if HAS_LIGHTGBM:
        model = lgb.LGBMClassifier(**p)
        callbacks = [lgb.log_evaluation(0)]
        if Xval is not None:
            callbacks.append(lgb.early_stopping(100, verbose=False))
        model.fit(Xtr, ytr, eval_set=[(Xval, yval)] if Xval is not None else None,
                  eval_metric="binary_logloss", callbacks=callbacks)
    else:
        model = HistGradientBoostingClassifier(max_iter=1000, learning_rate=0.05,
                                               random_state=42, class_weight="balanced")
        model.fit(Xtr, ytr)
    return model
