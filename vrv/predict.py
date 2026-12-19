"""Load the saved model artifact and produce prices, 80% conformal ranges, SHAP explanations
and estimated value-by-age curves. Used by both the Streamlit app and the FastAPI service.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from vrv import config as C


@lru_cache(maxsize=1)
def load_artifact(path: str | Path = C.MODEL_PATH) -> dict:
    return joblib.load(path)


def to_frame(records: list[dict] | dict) -> pd.DataFrame:
    if isinstance(records, dict):
        records = [records]
    df = pd.DataFrame(records)
    for c in C.NUMERIC_FEATURES:
        df[c] = pd.to_numeric(df[c])
    return df[C.FEATURES]


def predict_with_range(X: pd.DataFrame, art: dict | None = None) -> pd.DataFrame:
    art = art or load_artifact()
    log_pred = art["pipeline"].predict(X[C.FEATURES])
    q = art["conformal_q_log"]
    return pd.DataFrame({
        "predicted_price": np.exp(log_pred),
        "range_low": np.exp(log_pred - q),
        "range_high": np.exp(log_pred + q),
    }, index=X.index)


def _feature_of(col: str) -> str:
    """Map a transformed column name (e.g. 'cat__brand_BMW') back to its raw feature."""
    name = col.split("__", 1)[-1]
    for f in sorted(C.FEATURES, key=len, reverse=True):
        if name == f or name.startswith(f + "_"):
            return f
    return name


_EXPLAINERS: dict[int, object] = {}


def _explainer(art: dict):
    key = id(art["pipeline"])
    if key not in _EXPLAINERS:
        _EXPLAINERS[key] = _build_explainer(art)
    return _EXPLAINERS[key]


def _build_explainer(art: dict):
    import shap

    pipe = art["pipeline"]
    model = pipe.named_steps["model"]
    kind = art["model_name"]
    if kind in ("xgboost", "random_forest"):
        return shap.TreeExplainer(model)
    if kind == "ridge":
        return shap.LinearExplainer(model, art["shap_background"])
    raise ValueError("SHAP is not available for the median baseline")


def explain(X: pd.DataFrame, art: dict | None = None) -> pd.DataFrame:
    """SHAP values on the log-price scale, summed back to the original features.

    Returns one row per input with a column per feature plus 'base_value'. A SHAP value of
    +0.10 means this feature moved the prediction up by about exp(0.10)-1 = 10.5%.
    """
    art = art or load_artifact()
    pipe = art["pipeline"]
    Xt = pipe[:-1].transform(X[C.FEATURES])
    ex = _explainer(art)
    vals = np.asarray(ex.shap_values(Xt))
    df = pd.DataFrame(vals, columns=Xt.columns, index=X.index)
    agg = df.T.groupby([_feature_of(c) for c in df.columns]).sum().T
    base = ex.expected_value
    agg["base_value"] = float(np.ravel(base)[0])
    return agg[C.FEATURES + ["base_value"]]


def supported_models(art: dict | None = None) -> pd.DataFrame:
    art = art or load_artifact()
    return pd.DataFrame(art["catalogue"])


def value_curve(brand: str, model: str, km_per_year: float, ages=None,
                art: dict | None = None) -> pd.DataFrame:
    """Estimated asking price by age for a typical spec of one model.

    This compares different cars of different ages at one point in time (cross-section);
    it is an estimate of value by age, not a forecast for a particular car.
    """
    art = art or load_artifact()
    cat = supported_models(art)
    row = cat[(cat.brand == brand) & (cat.model == model)]
    if row.empty:
        raise KeyError(f"{brand} {model} is not a supported model")
    r = row.iloc[0]
    if ages is None:
        ages = np.arange(int(r.min_age), int(r.max_age) + 1)
    ages = np.asarray(ages)
    X = pd.DataFrame({
        "vehicle_age": ages,
        "km_driven": np.maximum(ages, 0.5) * km_per_year,
        "mileage": r.mileage, "engine": r.engine, "max_power": r.max_power, "seats": r.seats,
        "brand": brand, "model": model, "seller_type": "Dealer",
        "fuel_type": r.fuel_type, "transmission_type": r.transmission_type,
    })
    out = predict_with_range(X, art)
    out.insert(0, "vehicle_age", ages)
    out.insert(1, "km_driven", X["km_driven"].values)
    return out


@lru_cache(maxsize=1)
def load_metrics() -> dict:
    import json

    return json.loads(C.METRICS_PATH.read_text())


def coverage_caveat() -> str:
    m = load_metrics()["conformal"]
    return (f"The range is an {m['nominal_coverage']:.0%} conformal interval; on the held-out test set it "
            f"contained {m['test_coverage']:.1%} of asking prices (95% CI {m['test_coverage_ci95'][0]:.0%}–"
            f"{m['test_coverage_ci95'][1]:.0%}).")


def similar_listings(brand: str, model: str, age: int, max_rows: int = 8) -> pd.DataFrame:
    """Real historical listings of the same model within one year of the given age."""
    oof = pd.read_csv(C.OOF_CSV)
    s = oof[(oof.brand == brand) & (oof.model == model) & ((oof.vehicle_age - age).abs() <= 1)]
    return s.assign(_d=(s.vehicle_age - age).abs()).sort_values(["_d", "km_driven"]).head(max_rows).drop(columns="_d")
