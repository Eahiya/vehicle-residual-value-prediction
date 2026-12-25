"""Replace the price range with the method chosen by scripts/coverage_study.py.

The model itself is NOT changed: the saved pipeline (fit on train + validation) keeps making the
same point estimates, so every reported test error stays valid. Only the 80% range changes:

  * grouped 5-fold out-of-fold |log residuals| over all NON-TEST rows (968, not 172),
  * a separate conformal quantile for each third of predicted price (band edges from those
    out-of-fold predictions).

The test split is not read here. Its coverage was measured once for the original range and is
not re-measured, because the test result is what prompted this change.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vrv import config as C  # noqa: E402
from vrv import models as MD  # noqa: E402
from vrv.split import feature_groups  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from coverage_study import band_edges, band_of, conformal_q, oof_log_pred  # noqa: E402

if __name__ == "__main__":
    study = json.loads((C.REPORTS / "coverage_study.json").read_text())
    assert study["chosen"] == "cv_band", f"study chose {study['chosen']}; nothing to apply"
    m = json.loads(C.METRICS_PATH.read_text())
    alpha = m["tuning"]["ridge_alpha"]
    df = pd.read_csv(C.SPLITS_CSV)
    d = df[df.split != "test"].reset_index(drop=True)
    X, y = d[C.FEATURES], np.log(d[C.TARGET].to_numpy())
    oof = oof_log_pred(X, y, feature_groups(d).to_numpy(), lambda: MD.make_ridge(alpha), seed=C.RANDOM_STATE)
    res = np.abs(y - oof)
    edges = band_edges(oof)
    bands = band_of(oof, edges)
    qs = [conformal_q(res[bands == b]) for b in range(3)]

    art = joblib.load(C.MODEL_PATH)
    art["range_method"] = "cv_band"
    art["range_band_edges_log"] = [float(e) for e in edges]
    art["range_q_log_by_band"] = qs
    joblib.dump(art, C.MODEL_PATH)

    m["range"] = {
        "method": ("80% conformal range from grouped 5-fold out-of-fold |log residuals| over all non-test "
                   "listings, with a separate quantile for each third of predicted price"),
        "replaces": "the original split-conformal range (one quantile from 172 calibration rows)",
        "rows_used": int(len(d)),
        "band_edges_inr": [float(np.exp(e)) for e in edges],
        "q_log_by_band": qs,
        "multipliers_by_band": [[float(np.exp(-q)), float(np.exp(q))] for q in qs],
        "rows_per_band": [int((bands == b).sum()) for b in range(3)],
        "cv_coverage": study["methods"]["cv_band"]["coverage"],
        "cv_coverage_range_across_repeats": study["methods"]["cv_band"]["coverage_range_across_repeats"],
        "cv_coverage_by_price_band": study["methods"]["cv_band"]["coverage_by_price_band"],
        "cv_median_width_inr": study["methods"]["cv_band"]["median_width_inr"],
        "original_method_cv_coverage": study["methods"]["split"]["coverage"],
        "original_method_cv_coverage_by_price_band": study["methods"]["split"]["coverage_by_price_band"],
        "original_method_cv_median_width_inr": study["methods"]["split"]["median_width_inr"],
        "test_note": ("Not re-measured on the test split: the original range's 72.7% test coverage prompted the "
                      "change, so a second look at the same test rows would not be an independent check."),
    }
    C.METRICS_PATH.write_text(json.dumps(m, indent=1))

    # Deal Finder ranges and flags use the same new range on the saved out-of-fold estimates.
    lux = pd.read_csv(C.OOF_CSV)
    lp = np.log(lux.oof_predicted_price.to_numpy())
    q_row = np.asarray(qs)[band_of(lp, edges)]
    lux["oof_range_low"], lux["oof_range_high"] = np.exp(lp - q_row), np.exp(lp + q_row)
    lux["flag"] = np.select([lux[C.TARGET] > lux.oof_range_high, lux[C.TARGET] < lux.oof_range_low],
                            ["looks overpriced", "looks underpriced"], "within range")
    lux.to_csv(C.OOF_CSV, index=False)
    m["out_of_fold"]["flag_counts_with_new_range"] = {k: int(v) for k, v in lux.flag.value_counts().items()}
    C.METRICS_PATH.write_text(json.dumps(m, indent=1))
    print(json.dumps(m["range"], indent=1))
    print(m["out_of_fold"]["flag_counts_with_new_range"], "was", m["out_of_fold"]["flag_counts"])
