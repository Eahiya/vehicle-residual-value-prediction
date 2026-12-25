"""Export the saved final model's predictions on the calibration and test splits.

This does NOT train, tune or choose anything: it reloads models/model.joblib (already fixed and
already scored once on test by scripts/train.py) and saves row-level outputs so the app can show
them. Metrics computed from these files equal those in reports/metrics.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from vrv import config as C  # noqa: E402
from vrv.predict import load_artifact, predict_with_range  # noqa: E402

if __name__ == "__main__":
    art = load_artifact()
    df = pd.read_csv(C.SPLITS_CSV)
    cal = df[df.split == "calibration"].reset_index(drop=True)
    res = np.abs(np.log(cal[C.TARGET]) - art["pipeline"].predict(cal[C.FEATURES]))
    q_check = float(np.quantile(res, min(1.0, np.ceil((len(res) + 1) * 0.8) / len(res)), method="higher"))
    assert abs(q_check - art["conformal_q_log"]) < 1e-9, "calibration residuals do not match saved model"
    (C.REPORTS / "calibration_residuals.json").write_text(json.dumps(
        {"note": "absolute log residuals of the final model on the calibration split",
         "n": int(len(res)), "abs_log_residuals": sorted(float(x) for x in res)}, indent=1))

    test = df[df.split == "test"].reset_index(drop=True)
    pr = predict_with_range(test, art, original_range=True)  # the range that was scored once
    out = pd.concat([test.drop(columns="split"), pr], axis=1)
    out["abs_error"] = (out.predicted_price - out[C.TARGET]).abs()
    out["abs_pct_error"] = 100 * out.abs_error / out[C.TARGET]
    out["covered"] = (out[C.TARGET] >= out.range_low) & (out[C.TARGET] <= out.range_high)
    out.to_csv(C.REPORTS / "test_predictions.csv", index=False)
    m = json.loads(C.METRICS_PATH.read_text())
    assert abs(out.abs_error.mean() - m["test"]["overall"]["mae_inr"]["value"]) < 1, "test MAE mismatch"
    assert abs(out.covered.mean() - m["conformal"]["test_coverage"]) < 1e-9, "coverage mismatch"
    print(f"saved {len(res)} calibration residuals and {len(out)} test predictions; matches metrics.json")
