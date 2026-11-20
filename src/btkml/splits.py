"""Leak-free dataset splits.

The primary split is scaffold-disjoint (no Bemis-Murcko scaffold appears in
both train and test). A random split is kept only as an optimistic baseline
for comparison.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def scaffold_split(df: pd.DataFrame, test_size: float = 0.2,
                   seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    groups = df["scaffold"].fillna("").astype(str)
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_pos, test_pos = next(splitter.split(df, groups=groups))
    return np.asarray(train_pos), np.asarray(test_pos)


def random_split(df: pd.DataFrame, test_size: float = 0.2,
                 seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    pos = np.arange(len(df))
    train_pos, test_pos = train_test_split(pos, test_size=test_size, random_state=seed)
    return np.asarray(train_pos), np.asarray(test_pos)


def carve_validation(df: pd.DataFrame, train_pos: np.ndarray, groups: pd.Series,
                     val_size: float, seed: int, scaffold_aware: bool) -> tuple[np.ndarray, np.ndarray]:
    """Split the training indices into (train, validation) without leakage."""
    sub = df.iloc[train_pos]
    if scaffold_aware:
        g = groups.iloc[train_pos].fillna("").astype(str)
        splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
        a, b = next(splitter.split(sub, groups=g))
    else:
        a, b = train_test_split(np.arange(len(sub)), test_size=val_size, random_state=seed)
    return train_pos[np.asarray(a)], train_pos[np.asarray(b)]
