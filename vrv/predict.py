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


def range_q(log_pred: np.ndarray, art: dict, original: bool = False) -> np.ndarray:
    """Half-width of the 80% range in log space for each prediction.

    Default: the price-banded range chosen by scripts/coverage_study.py. `original=True` gives the
    first split-conformal range, kept only to reproduce the one-off test-set evaluation.
    """
    if original or "range_q_log_by_band" not in art:
        return np.full(len(log_pred), art["conformal_q_log"])
    band = np.searchsorted(np.asarray(art["range_band_edges_log"]), log_pred)
    return np.asarray(art["range_q_log_by_band"])[band]


def predict_with_range(X: pd.DataFrame, art: dict | None = None, original_range: bool = False) -> pd.DataFrame:
    art = art or load_artifact()
    log_pred = art["pipeline"].predict(X[C.FEATURES])
    q = range_q(log_pred, art, original_range)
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
    m = load_metrics()
    r, c = m["range"], m["conformal"]
    return (f"The 80% range is set separately for cheaper, mid-priced and pricier cars. In cross-validation on "
            f"{r['rows_used']} non-test listings it contained {r['cv_coverage']:.1%} of asking prices. The first, "
            f"simpler range contained {c['test_coverage']:.1%} on the held-out test set, which prompted the change.")


def similar_listings(brand: str, model: str, age: int, max_rows: int = 8) -> pd.DataFrame:
    """Real historical listings of the same model within one year of the given age."""
    oof = pd.read_csv(C.OOF_CSV)
    s = oof[(oof.brand == brand) & (oof.model == model) & ((oof.vehicle_age - age).abs() <= 1)]
    return s.assign(_d=(s.vehicle_age - age).abs()).sort_values(["_d", "km_driven"]).head(max_rows).drop(columns="_d")


@lru_cache(maxsize=1)
def calibration_residuals() -> np.ndarray:
    """Absolute log residuals of the final model on the calibration split (saved by
    scripts/export_eval.py). Used to say how unusual a gap between price and estimate is."""
    import json

    return np.asarray(json.loads((C.REPORTS / "calibration_residuals.json").read_text())["abs_log_residuals"])


def price_check(car: dict, asking_price: float, art: dict | None = None) -> dict:
    """Compare an asking price with the model's estimate and 80% range."""
    if asking_price <= 0:
        raise ValueError("asking_price must be positive")
    art = art or load_artifact()
    pr = predict_with_range(to_frame(car), art).iloc[0]
    gap = float(np.log(asking_price) - np.log(pr.predicted_price))
    res = calibration_residuals()
    share_as_far = float((res >= abs(gap)).mean())
    if asking_price > pr.range_high:
        verdict = "above range"
    elif asking_price < pr.range_low:
        verdict = "below range"
    else:
        verdict = "within range"
    return {
        "asking_price": float(asking_price), "predicted_price": float(pr.predicted_price),
        "range_low": float(pr.range_low), "range_high": float(pr.range_high),
        "difference_pct": 100 * (asking_price / pr.predicted_price - 1), "verdict": verdict,
        "share_of_listings_at_least_as_far": share_as_far,
    }


def keep_projection(car: dict, years: int = 3, km_per_year: float | None = None,
                    art: dict | None = None) -> pd.DataFrame:
    """Estimated asking price of the same car if it were 1..years years older with more km.

    Cross-sectional estimate: it shows what similar older listings ask today, not a forecast.
    """
    art = art or load_artifact()
    if km_per_year is None:
        km_per_year = car["km_driven"] / max(car["vehicle_age"], 1)
    rows = [dict(car, vehicle_age=car["vehicle_age"] + k, km_driven=int(car["km_driven"] + k * km_per_year))
            for k in range(years + 1)]
    X = to_frame(rows)
    out = predict_with_range(X, art)
    out.insert(0, "years_from_now", range(years + 1))
    out.insert(1, "vehicle_age", X["vehicle_age"].values)
    out.insert(2, "km_driven", X["km_driven"].values)
    out["change_vs_now_pct"] = 100 * (out.predicted_price / out.predicted_price.iloc[0] - 1)
    return out


def budget_options(budget: float, km_per_year: float = 10_000, years_to_keep: int = 3,
                   art: dict | None = None) -> pd.DataFrame:
    """For each supported model, the youngest age whose estimated asking price fits the budget.

    Uses each model's typical specification and a dealer seller, like the value curves. The value
    lost while keeping the car is a cross-sectional estimate (what older listings ask today), not a
    forecast, and covers depreciation only (no fuel, insurance or servicing).
    """
    if budget <= 0:
        raise ValueError("budget must be positive")
    art = art or load_artifact()
    rows = []
    for r in supported_models(art).itertuples():
        ages = np.arange(int(r.min_age), int(r.max_age) + 1)
        curve = value_curve(r.brand, r.model, km_per_year, ages=ages, art=art)
        fits = curve[curve.predicted_price <= budget]
        if fits.empty:
            continue
        buy = fits.iloc[0]
        later = value_curve(r.brand, r.model, km_per_year, ages=[int(buy.vehicle_age) + years_to_keep], art=art).iloc[0]
        loss = float(buy.predicted_price - later.predicted_price)
        km = years_to_keep * km_per_year
        rows.append({
            "brand": r.brand, "model": r.model, "listings": int(r.listings),
            "buy_age": int(buy.vehicle_age), "buy_km": int(buy.km_driven),
            "buy_price": float(buy.predicted_price), "buy_low": float(buy.range_low), "buy_high": float(buy.range_high),
            "price_after": float(later.predicted_price), "value_lost": loss,
            "value_lost_per_year": loss / years_to_keep, "value_lost_per_km": loss / km if km else float("nan"),
            "budget_left": float(budget - buy.predicted_price),
            "beyond_data": int(buy.vehicle_age) + years_to_keep > int(r.max_age),
        })
    out = pd.DataFrame(rows)
    return out.sort_values("value_lost_per_year").reset_index(drop=True) if len(out) else out


def price_grid(brand: str, model: str, ages=None, kms=None, art: dict | None = None) -> pd.DataFrame:
    """Estimated asking price for every age x km combination of one model's typical specification."""
    art = art or load_artifact()
    cat = supported_models(art)
    row = cat[(cat.brand == brand) & (cat.model == model)]
    if row.empty:
        raise KeyError(f"{brand} {model} is not a supported model")
    r = row.iloc[0]
    ages = np.arange(int(r.min_age), int(r.max_age) + 1) if ages is None else np.asarray(ages)
    kms = np.arange(10_000, 160_001, 10_000) if kms is None else np.asarray(kms)
    a, k = np.meshgrid(ages, kms, indexing="ij")
    car = dict(brand=brand, model=model, seller_type="Dealer", fuel_type=r.fuel_type,
               transmission_type=r.transmission_type, mileage=r.mileage, engine=r.engine,
               max_power=r.max_power, seats=r.seats)
    X = to_frame([dict(car, vehicle_age=int(x), km_driven=int(y)) for x, y in zip(a.ravel(), k.ravel(), strict=True)])
    out = predict_with_range(X, art)
    out.insert(0, "vehicle_age", X["vehicle_age"].values)
    out.insert(1, "km_driven", X["km_driven"].values)
    return out
