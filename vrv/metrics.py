"""Metrics in rupees with bootstrap 95% confidence intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import r2_score

from vrv import config as C


def point_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ape = np.abs(y_pred - y_true) / y_true
    return {
        "mae_inr": float(np.mean(np.abs(y_pred - y_true))),
        "mdape_pct": float(100 * np.median(ape)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        "r2_log": float(r2_score(np.log(y_true), np.log(y_pred))) if len(y_true) > 1 else float("nan"),
    }


def bootstrap_metrics(y_true, y_pred, n_boot: int = 1000, seed: int = C.RANDOM_STATE) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    rng = np.random.default_rng(seed)
    base = point_metrics(y_true, y_pred)
    n = len(y_true)
    samples = {k: [] for k in base}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        m = point_metrics(y_true[i], y_pred[i])
        for k, v in m.items():
            samples[k].append(v)
    out = {"n": int(n)}
    for k, v in base.items():
        lo, hi = np.nanpercentile(samples[k], [2.5, 97.5])
        out[k] = {"value": v, "ci95": [float(lo), float(hi)]}
    return out


def paired_mae_diff(y_true, pred_a, pred_b, n_boot: int = 2000, seed: int = C.RANDOM_STATE) -> dict:
    """MAE(a) - MAE(b) with bootstrap CI. Positive => b is better."""
    y_true, a, b = (np.asarray(v, float) for v in (y_true, pred_a, pred_b))
    ea, eb = np.abs(a - y_true), np.abs(b - y_true)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = [float(np.mean(ea[i] - eb[i])) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    return {"mae_diff_inr": float(np.mean(ea - eb)), "ci95": [float(np.percentile(diffs, 2.5)),
                                                             float(np.percentile(diffs, 97.5))],
            "relative_improvement_pct": float(100 * (ea.mean() - eb.mean()) / ea.mean())}


def by_group(df, group_col: str, y_col: str, pred_col: str, n_boot: int = 1000) -> dict:
    out = {}
    for g, sub in df.groupby(group_col):
        if len(sub) < C.MIN_LISTINGS:
            out[g] = {"n": int(len(sub)), "suppressed": True,
                      "reason": f"fewer than {C.MIN_LISTINGS} rows; results hidden"}
        else:
            out[g] = {**bootstrap_metrics(sub[y_col], sub[pred_col], n_boot), "suppressed": False}
    return out
