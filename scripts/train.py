"""Train, compare, select, calibrate and evaluate the residual value model.

Protocol (see docs/decisions.md):
  * Splits are fixed in data/processed/luxury_splits.csv (made before any preprocessing).
  * Hyperparameters are tuned by grouped 5-fold CV on the TRAIN split only.
  * Models are compared on the VALIDATION split (luxury cars only).
  * The chosen model is refit on TRAIN+VALIDATION, the 80% conformal range is set on
    CALIBRATION, and the TEST split is scored exactly once at the end.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from vrv import config as C  # noqa: E402
from vrv import metrics as M  # noqa: E402
from vrv import models as MD  # noqa: E402
from vrv.split import feature_groups  # noqa: E402

N_TRIALS = 50
CLEAR_WIN_PCT = 5.0  # XGBoost must cut validation MAE by >= 5% AND have a paired CI above 0


def cv_mae(pipe, X, y, groups, extra_X=None, extra_y=None, n_splits=5) -> float:
    errs = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        Xtr, ytr = X.iloc[tr], y[tr]
        if extra_X is not None:
            Xtr, ytr = pd.concat([Xtr, extra_X]), np.concatenate([ytr, extra_y])
        p = clone(pipe).fit(Xtr, ytr)
        errs.append(np.abs(np.exp(p.predict(X.iloc[te])) - np.exp(y[te])))
    return float(np.mean(np.concatenate(errs)))


def main() -> None:
    t0 = time.time()
    df = pd.read_csv(C.SPLITS_CSV)
    allc = pd.read_csv(C.ALL_CLEAN)
    nonlux = allc[~allc["brand"].isin(C.LUXURY_BRANDS)].reset_index(drop=True)
    parts = {s: df[df.split == s].reset_index(drop=True) for s in ["train", "validation", "calibration", "test"]}
    X = {s: p[C.FEATURES] for s, p in parts.items()}
    y = {s: np.log(p[C.TARGET].to_numpy()) for s, p in parts.items()}
    Xn, yn = nonlux[C.FEATURES], np.log(nonlux[C.TARGET].to_numpy())
    g_train = feature_groups(parts["train"]).to_numpy()
    report: dict = {
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "target": "log(selling_price); errors reported in rupees after exp()",
        "data": {"luxury_rows": int(len(df)), "non_luxury_rows_available": int(len(nonlux)),
                 "split_sizes": {s: int(len(p)) for s, p in parts.items()}},
    }

    # ---------- tuning on TRAIN only (grouped CV)
    ridge_cv = {a: cv_mae(MD.make_ridge(a), X["train"], y["train"], g_train) for a in [0.1, 0.3, 1, 3, 10, 30]}
    best_alpha = min(ridge_cv, key=ridge_cv.get)
    print("ridge alpha CV:", ridge_cv)

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 1200, step=100),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            max_depth=trial.suggest_int("max_depth", 2, 7),
            min_child_weight=trial.suggest_float("min_child_weight", 1, 10, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 1, log=True),
        )
        return cv_mae(MD.make_xgb(**params), X["train"], y["train"], g_train)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=C.RANDOM_STATE))
    study.optimize(objective, n_trials=N_TRIALS)
    xgb_params = study.best_params
    print("xgb best CV MAE", study.best_value, xgb_params)
    report["tuning"] = {
        "method": "grouped 5-fold CV on the luxury TRAIN split, objective = MAE in rupees",
        "ridge_alpha_cv_mae_inr": {str(k): v for k, v in ridge_cv.items()}, "ridge_alpha": best_alpha,
        "xgboost_optuna_trials": N_TRIALS, "xgboost_best_cv_mae_inr": float(study.best_value),
        "xgboost_params": xgb_params, "xgboost_monotone_constraints": MD.MONOTONE,
        "random_forest_params": "fixed: 500 trees, min_samples_leaf=2, max_features=0.5",
    }

    factories = {
        "median_baseline": MD.make_baseline,
        "ridge": lambda: MD.make_ridge(best_alpha),
        "random_forest": MD.make_rf,
        "xgboost": lambda: MD.make_xgb(**xgb_params),
    }

    # ---------- compare on VALIDATION (luxury) for two training sets
    val_true = np.exp(y["validation"])
    val_preds, comparison = {}, {}
    for train_set in ["luxury_only", "all_cars"]:
        Xtr, ytr = X["train"], y["train"]
        if train_set == "all_cars":
            Xtr, ytr = pd.concat([Xtr, Xn]), np.concatenate([ytr, yn])
        for name, fac in factories.items():
            p = fac().fit(Xtr, ytr)
            pred = np.exp(p.predict(X["validation"]))
            val_preds[(name, train_set)] = pred
            comparison[f"{name}|{train_set}"] = M.bootstrap_metrics(val_true, pred)
            print(f"{train_set:12s} {name:16s} MAE {comparison[f'{name}|{train_set}']['mae_inr']['value']:,.0f}")
    report["validation_comparison"] = comparison

    def vmae(name, ts):
        return comparison[f"{name}|{ts}"]["mae_inr"]["value"]

    best_ts = {n: min(["luxury_only", "all_cars"], key=lambda ts: vmae(n, ts)) for n in factories}
    simple = [n for n in ["median_baseline", "ridge", "random_forest"]]
    best_simple = min(simple, key=lambda n: vmae(n, best_ts[n]))
    diff = M.paired_mae_diff(val_true, val_preds[(best_simple, best_ts[best_simple])],
                             val_preds[("xgboost", best_ts["xgboost"])])
    xgb_clear = diff["relative_improvement_pct"] >= CLEAR_WIN_PCT and diff["ci95"][0] > 0
    chosen = "xgboost" if xgb_clear else best_simple
    chosen_ts = best_ts[chosen]
    ts_diff = M.paired_mae_diff(val_true, val_preds[(chosen, "all_cars")], val_preds[(chosen, "luxury_only")])
    report["selection"] = {
        "rule": (f"XGBoost is used only if it lowers validation MAE by >= {CLEAR_WIN_PCT}% versus the best simpler "
                 "model AND the paired-bootstrap 95% CI of the MAE difference is entirely above zero; otherwise "
                 "the best simpler model is used. For each model the training set (luxury only vs all cars) with "
                 "the lower luxury-validation MAE is used."),
        "best_training_set_per_model": best_ts,
        "best_simpler_model": best_simple,
        "xgboost_vs_best_simpler": diff,
        "xgboost_clearly_better": bool(xgb_clear),
        "chosen_model": chosen,
        "chosen_training_set": chosen_ts,
        "chosen_model_all_cars_minus_luxury_only_mae": {
            **ts_diff, "note": "positive = training on luxury only is better for the chosen model"},
    }
    print(json.dumps(report["selection"], indent=1))

    # ---------- final fit on TRAIN+VALIDATION, calibrate on CALIBRATION
    Xfit = pd.concat([X["train"], X["validation"]])
    yfit = np.concatenate([y["train"], y["validation"]])
    if chosen_ts == "all_cars":
        Xfit, yfit = pd.concat([Xfit, Xn]), np.concatenate([yfit, yn])
    final = factories[chosen]().fit(Xfit, yfit)
    cal_res = np.abs(y["calibration"] - final.predict(X["calibration"]))
    n_cal = len(cal_res)
    level = 0.80
    q = float(np.quantile(cal_res, min(1.0, np.ceil((n_cal + 1) * level) / n_cal), method="higher"))

    # ---------- TEST: used once
    test = parts["test"].copy()
    lp = final.predict(X["test"])
    test["pred"] = np.exp(lp)
    test["low"], test["high"] = np.exp(lp - q), np.exp(lp + q)
    test["covered"] = (test[C.TARGET] >= test["low"]) & (test[C.TARGET] <= test["high"])
    rng = np.random.default_rng(C.RANDOM_STATE)
    cov = test["covered"].to_numpy()
    cov_boot = [cov[rng.integers(0, len(cov), len(cov))].mean() for _ in range(2000)]
    report["test"] = {
        "note": "Test split scored once, after all choices were fixed.",
        "overall": M.bootstrap_metrics(test[C.TARGET], test["pred"]),
        "by_brand": M.by_group(test, "brand", C.TARGET, "pred"),
        "by_model": M.by_group(test.assign(bm=test.brand + " " + test.model), "bm", C.TARGET, "pred"),
    }
    report["conformal"] = {
        "method": "split conformal on absolute log-price residuals (calibration split)",
        "nominal_coverage": level, "calibration_rows": int(n_cal), "q_log": q,
        "range_multiplier_low": float(np.exp(-q)), "range_multiplier_high": float(np.exp(q)),
        "test_coverage": float(cov.mean()),
        "test_coverage_ci95": [float(np.percentile(cov_boot, 2.5)), float(np.percentile(cov_boot, 97.5))],
        "test_median_range_width_inr": float(np.median(test["high"] - test["low"])),
        "test_coverage_by_brand": {b: ({"n": int(len(s)), "coverage": float(s.covered.mean())}
                                       if len(s) >= C.MIN_LISTINGS else {"n": int(len(s)), "suppressed": True})
                                   for b, s in test.groupby("brand")},
    }
    print(json.dumps({"test": report["test"]["overall"], "conformal": report["conformal"]}, indent=1))

    # ---------- out-of-fold predictions for every luxury listing (Deal Finder)
    lux = df.drop(columns="split").reset_index(drop=True)
    oof = np.zeros(len(lux))
    for tr, te in GroupKFold(n_splits=5).split(lux, groups=feature_groups(lux)):
        Xtr, ytr = lux.iloc[tr][C.FEATURES], np.log(lux.iloc[tr][C.TARGET].to_numpy())
        if chosen_ts == "all_cars":
            Xtr, ytr = pd.concat([Xtr, Xn]), np.concatenate([ytr, yn])
        oof[te] = factories[chosen]().fit(Xtr, ytr).predict(lux.iloc[te][C.FEATURES])
    lux["oof_predicted_price"] = np.exp(oof)
    lux["oof_range_low"], lux["oof_range_high"] = np.exp(oof - q), np.exp(oof + q)
    lux["price_vs_estimate_pct"] = 100 * (lux[C.TARGET] / lux["oof_predicted_price"] - 1)
    lux["flag"] = np.select([lux[C.TARGET] > lux["oof_range_high"], lux[C.TARGET] < lux["oof_range_low"]],
                            ["looks overpriced", "looks underpriced"], "within range")
    counts = lux.groupby(["brand", "model"]).size()
    lux["model_listings"] = [int(counts[(b, m)]) for b, m in zip(lux.brand, lux.model, strict=False)]
    lux.to_csv(C.OOF_CSV, index=False)
    report["out_of_fold"] = {
        "method": "grouped 5-fold CV over all luxury listings with the chosen model configuration",
        **M.bootstrap_metrics(lux[C.TARGET], lux["oof_predicted_price"]),
        "oof_range_coverage": float(((lux[C.TARGET] >= lux.oof_range_low) & (lux[C.TARGET] <= lux.oof_range_high)).mean()),
        "flag_counts": {k: int(v) for k, v in lux["flag"].value_counts().items()},
    }

    # ---------- catalogue of supported models (>= MIN_LISTINGS listings)
    cat = []
    for (b, m), s in lux.groupby(["brand", "model"]):
        if len(s) < C.MIN_LISTINGS:
            continue
        cat.append({
            "brand": b, "model": m, "listings": int(len(s)),
            "min_age": int(np.percentile(s.vehicle_age, 5)), "max_age": int(np.percentile(s.vehicle_age, 95)),
            "median_km_per_year": float((s.km_driven / s.vehicle_age.clip(lower=1)).median()),
            "mileage": float(s.mileage.median()), "engine": float(s.engine.median()),
            "max_power": float(s.max_power.median()), "seats": int(s.seats.mode()[0]),
            "fuel_type": s.fuel_type.mode()[0], "transmission_type": s.transmission_type.mode()[0],
            "fuel_types": sorted(s.fuel_type.unique().tolist()),
            "transmission_types": sorted(s.transmission_type.unique().tolist()),
        })
    cat = sorted(cat, key=lambda r: (r["brand"], r["model"]))

    # ---------- SHAP (global)
    artifact = {
        "pipeline": final, "model_name": chosen, "training_set": chosen_ts,
        "conformal_q_log": q, "conformal_level": level, "catalogue": cat,
        "allowed": {c: sorted(lux[c].unique().tolist()) for c in ["seller_type", "fuel_type", "transmission_type"]},
        "numeric_ranges": {c: [float(lux[c].min()), float(lux[c].max())] for c in C.NUMERIC_FEATURES},
        "shap_background": final[:-1].transform(X["train"].sample(min(200, len(X["train"])), random_state=0))
        if chosen != "median_baseline" else None,
        "trained_utc": report["generated_utc"],
        "data_sha256": hashlib.sha256(C.RAW_CSV.read_bytes()).hexdigest(),
    }
    if chosen != "median_baseline":
        from vrv.predict import explain
        sv = explain(lux[C.FEATURES], artifact)
        imp = sv[C.FEATURES].abs().mean().sort_values(ascending=False)
        report["shap_global_mean_abs_log"] = {k: float(v) for k, v in imp.items()}
        sv.to_csv(C.PROCESSED_DIR / "luxury_shap_values.csv", index=False)
    C.MODELS.mkdir(exist_ok=True)
    joblib.dump(artifact, C.MODEL_PATH, compress=3)
    report["runtime_seconds"] = round(time.time() - t0, 1)
    C.METRICS_PATH.write_text(json.dumps(report, indent=2, default=float))
    print("saved", C.MODEL_PATH, "and", C.METRICS_PATH, f"in {report['runtime_seconds']}s")


if __name__ == "__main__":
    main()
