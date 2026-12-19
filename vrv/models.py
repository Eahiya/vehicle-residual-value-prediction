"""Model definitions. Every model is a scikit-learn Pipeline that maps raw feature columns
to log(selling_price). Preprocessing lives inside the pipeline so it is fit on training
rows only. No feature is derived from price.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from vrv import config as C

LOG_NUMERIC = ["km_driven"]
PLAIN_NUMERIC = [c for c in C.NUMERIC_FEATURES if c not in LOG_NUMERIC]


class MedianBaseline(RegressorMixin, BaseEstimator):
    """Median log-price of the same brand+model in training; falls back to brand, then overall."""

    def fit(self, X: pd.DataFrame, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.model_med_ = y.groupby([X["brand"], X["model"]]).median().to_dict()
        self.brand_med_ = y.groupby(X["brand"]).median().to_dict()
        self.global_med_ = float(y.median())
        return self

    def predict(self, X: pd.DataFrame):
        out = []
        for b, m in zip(X["brand"], X["model"], strict=False):
            v = self.model_med_.get((b, m), self.brand_med_.get(b, self.global_med_))
            out.append(v)
        return np.asarray(out, dtype=float)


def _ohe() -> OneHotEncoder:
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def linear_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), PLAIN_NUMERIC),
        ("lognum", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                             ("sc", StandardScaler())]), LOG_NUMERIC),
        ("cat", _ohe(), C.CATEGORICAL_FEATURES),
    ]).set_output(transform="pandas")


def tree_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", "passthrough", C.NUMERIC_FEATURES),
        ("cat", _ohe(), C.CATEGORICAL_FEATURES),
    ]).set_output(transform="pandas")


def make_baseline() -> Pipeline:
    return Pipeline([("model", MedianBaseline())])


def make_ridge(alpha: float = 1.0) -> Pipeline:
    return Pipeline([("prep", linear_preprocessor()), ("model", Ridge(alpha=alpha))])


def make_rf(**kw) -> Pipeline:
    params = dict(n_estimators=500, min_samples_leaf=2, max_features=0.5, n_jobs=-1,
                  random_state=C.RANDOM_STATE)
    params.update(kw)
    return Pipeline([("prep", tree_preprocessor()), ("model", RandomForestRegressor(**params))])


# Asking price should not rise with age or kilometres, other things equal.
MONOTONE = {"num__vehicle_age": -1, "num__km_driven": -1}


def make_xgb(**kw) -> Pipeline:
    params = dict(n_estimators=600, learning_rate=0.05, max_depth=4, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=2, reg_lambda=1.0, reg_alpha=0.0,
                  monotone_constraints=MONOTONE, tree_method="hist", n_jobs=4,
                  random_state=C.RANDOM_STATE)
    params.update(kw)
    return Pipeline([("prep", tree_preprocessor()), ("model", XGBRegressor(**params))])
