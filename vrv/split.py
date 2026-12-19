"""Train / validation / calibration / test split, made BEFORE any preprocessing.

Rows with identical feature values (different listings of the same spec) are kept in the
same split (group split) so a near-copy of a test car can never appear in training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vrv import config as C

SPLIT_FRACTIONS = {"train": 0.55, "validation": 0.15, "calibration": 0.15, "test": 0.15}


def feature_groups(df: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(df[C.FEATURES], index=False).astype("int64")


def assign_splits(df: pd.DataFrame, seed: int = C.RANDOM_STATE) -> pd.Series:
    """Stratified-by-brand group split. Returns a Series of split names aligned to df."""
    rng = np.random.default_rng(seed)
    groups = feature_groups(df)
    gdf = pd.DataFrame({"group": groups, "brand": df["brand"].values}).drop_duplicates("group")
    # Rare brands pooled so each stratum is large enough to split.
    counts = df["brand"].value_counts()
    gdf["stratum"] = np.where(gdf["brand"].map(counts) >= C.MIN_LISTINGS, gdf["brand"], "_rare")
    names = list(SPLIT_FRACTIONS)
    cum = np.cumsum([SPLIT_FRACTIONS[n] for n in names])
    group_to_split = {}
    for _, sub in gdf.groupby("stratum"):
        g = sub["group"].to_numpy().copy()
        rng.shuffle(g)
        cuts = np.round(cum * len(g)).astype(int)
        start = 0
        for name, end in zip(names, cuts, strict=False):
            for x in g[start:end]:
                group_to_split[x] = name
            start = end
    return groups.map(group_to_split).rename("split")
