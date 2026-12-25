"""Compare ways of setting the 80% price range, using NON-TEST listings only.

Why: the original split-conformal range (set on 172 calibration rows) contained 72.7% of test
asking prices, below its 80% target. The test split has already been scored once and is not
used here at all.

Design: repeated grouped 5-fold cross-validation over train + validation + calibration rows.
For each outer fold, every method sets its range using only the other folds, and coverage is
measured on the held-out fold.

Methods
  split     the original method: hold out a calibration share of the rows (as in the real
            split, 172 of 968), fit on the rest, take the conformal 80% quantile of |log residual|.
  cv        fit on all rows; take the conformal quantile of grouped 5-fold out-of-fold
            |log residuals| over all rows (a CV+-style pooled calibration, ~5x more residuals).
  cv_band   as cv, but a separate quantile for each third of predicted price (Mondrian).

Decision rule, fixed before running:
  1. A method qualifies if its pooled coverage is within 2 points of 80% (78-82%).
  2. Among qualifying methods, prefer the one whose worst price-band coverage is closest to 80%;
     if that difference is under 2 points, prefer the simpler method (cv over cv_band).
  3. If no method qualifies, keep the original and report that.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from vrv import config as C  # noqa: E402
from vrv import models as MD  # noqa: E402
from vrv.split import feature_groups  # noqa: E402

LEVEL = 0.80
SEEDS = [0, 1, 2, 3, 4]
CAL_SHARE = 172 / 968
OUT = C.REPORTS / "coverage_study.json"


def conformal_q(res: np.ndarray, level: float = LEVEL) -> float:
    n = len(res)
    return float(np.quantile(res, min(1.0, np.ceil((n + 1) * level) / n), method="higher"))


def oof_log_pred(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, make, seed: int) -> np.ndarray:
    out = np.zeros(len(y))
    for tr, te in GroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
        out[te] = make().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    return out


def band_edges(logp: np.ndarray) -> np.ndarray:
    return np.quantile(logp, [1 / 3, 2 / 3])


def band_of(logp: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges, logp)


def main() -> None:
    df = pd.read_csv(C.SPLITS_CSV)
    alpha = json.loads(C.METRICS_PATH.read_text())["tuning"]["ridge_alpha"]

    def make():
        return MD.make_ridge(alpha)

    d = df[df.split != "test"].reset_index(drop=True)
    X, y = d[C.FEATURES], np.log(d[C.TARGET].to_numpy())
    g = feature_groups(d).to_numpy()
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for tr, te in GroupKFold(5, shuffle=True, random_state=100 + seed).split(X, y, g):
            Xr, yr, gr = X.iloc[tr], y[tr], g[tr]
            Xh, yh = X.iloc[te], y[te]
            # split: group-wise calibration hold-out inside the rest
            ug = np.unique(gr)
            cal_groups = set(rng.choice(ug, size=int(round(CAL_SHARE * len(ug))), replace=False))
            is_cal = np.array([x in cal_groups for x in gr])
            m_split = make().fit(Xr[~is_cal], yr[~is_cal])
            q_split = conformal_q(np.abs(yr[is_cal] - m_split.predict(Xr[is_cal])))
            p_split = m_split.predict(Xh)
            # cv and cv_band: pooled out-of-fold residuals on the rest, model fit on all of it
            oof = oof_log_pred(Xr, yr, gr, make, seed)
            res = np.abs(yr - oof)
            q_cv = conformal_q(res)
            edges = band_edges(oof)
            q_band = np.array([conformal_q(res[band_of(oof, edges) == b]) for b in range(3)])
            p_full = make().fit(Xr, yr).predict(Xh)
            hb = band_of(p_full, edges)
            for method, pred, qv in [("split", p_split, np.full(len(yh), q_split)),
                                     ("cv", p_full, np.full(len(yh), q_cv)),
                                     ("cv_band", p_full, q_band[hb])]:
                for i in range(len(yh)):
                    rows.append({"seed": seed, "method": method, "band": int(band_of(pred[i:i + 1], edges)[0]),
                                 "covered": bool(abs(yh[i] - pred[i]) <= qv[i]),
                                 "width_inr": float(np.exp(pred[i] + qv[i]) - np.exp(pred[i] - qv[i]))})
    r = pd.DataFrame(rows)
    summary = {}
    for method, s in r.groupby("method"):
        per_seed = s.groupby("seed").covered.mean()
        bands = s.groupby("band").covered.mean()
        summary[method] = {
            "coverage": float(s.covered.mean()),
            "coverage_range_across_repeats": [float(per_seed.min()), float(per_seed.max())],
            "coverage_by_price_band": {["lower third", "middle third", "upper third"][b]: float(v)
                                       for b, v in bands.items()},
            "worst_band_coverage": float(bands.min()),
            "median_width_inr": float(s.width_inr.median()),
        }
    qualifying = [m for m in ["cv", "cv_band", "split"] if abs(summary[m]["coverage"] - LEVEL) <= 0.02]
    if not qualifying:
        chosen, why = "split", "no method came within 2 points of 80%; the original is kept"
    else:
        best = min(qualifying, key=lambda m: abs(summary[m]["worst_band_coverage"] - LEVEL))
        if best == "cv_band" and "cv" in qualifying and abs(
                abs(summary["cv"]["worst_band_coverage"] - LEVEL)
                - abs(summary["cv_band"]["worst_band_coverage"] - LEVEL)) < 0.02:
            best = "cv"
        chosen, why = best, "closest to 80% overall and across price bands under the pre-set rule"
    report = {
        "note": "Non-test listings only (train + validation + calibration); the test split is not used.",
        "rows": int(len(d)), "repeats": len(SEEDS), "folds": 5, "level": LEVEL,
        "decision_rule": __doc__.split("Decision rule, fixed before running:")[1].strip(),
        "methods": summary, "chosen": chosen, "reason": why,
    }
    OUT.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
