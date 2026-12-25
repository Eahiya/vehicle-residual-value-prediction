import numpy as np
import pandas as pd
import pytest

from vrv import config as C
from vrv.formatting import inr

pytestmark = pytest.mark.skipif(not C.MODEL_PATH.exists(), reason="model not trained")


@pytest.fixture(scope="module")
def art():
    from vrv.predict import load_artifact
    return load_artifact()


CAR = dict(brand="BMW", model="5 Series", vehicle_age=5, km_driven=45000, seller_type="Dealer",
           fuel_type="Diesel", transmission_type="Automatic", mileage=18.0, engine=1995, max_power=190.0, seats=5)


def test_prediction_positive_and_inside_range(art):
    from vrv.predict import predict_with_range, to_frame
    p = predict_with_range(to_frame(CAR), art).iloc[0]
    assert 0 < p.range_low < p.predicted_price < p.range_high
    assert 1e5 < p.predicted_price < 5e7


def test_older_and_higher_km_cars_are_not_worth_more(art):
    from vrv.predict import predict_with_range, to_frame
    rows = [dict(CAR, vehicle_age=a) for a in (3, 6, 9)] + [dict(CAR, km_driven=k) for k in (20000, 80000)]
    p = predict_with_range(to_frame(rows), art).predicted_price.to_numpy()
    assert p[0] > p[1] > p[2]
    assert p[3] >= p[4]


def test_shap_sums_to_prediction(art):
    from vrv.predict import explain, predict_with_range, to_frame
    X = to_frame([CAR, dict(CAR, model="3 Series", vehicle_age=9)])
    sv = explain(X, art)
    log_pred = np.log(predict_with_range(X, art).predicted_price.to_numpy())
    np.testing.assert_allclose(sv[C.FEATURES].sum(axis=1) + sv.base_value, log_pred, atol=1e-6)


def test_value_curve_decreasing(art):
    from vrv.predict import value_curve
    c = value_curve("Mercedes-Benz", "E-Class", 8000, art=art)
    assert (np.diff(c.predicted_price) < 0).all()


def test_catalogue_only_models_with_enough_listings(art):
    assert all(r["listings"] >= C.MIN_LISTINGS for r in art["catalogue"])


def test_no_price_derived_features(art):
    assert C.TARGET not in C.FEATURES
    assert not any("price" in f for f in C.FEATURES)


def test_metrics_file_contents():
    import json
    m = json.loads(C.METRICS_PATH.read_text())
    for k in ["mae_inr", "mdape_pct", "r2"]:
        v = m["test"]["overall"][k]
        assert v["ci95"][0] <= v["value"] <= v["ci95"][1]
    assert 0 < m["conformal"]["test_coverage"] <= 1
    for _b, v in m["test"]["by_brand"].items():
        assert v["suppressed"] == (v["n"] < C.MIN_LISTINGS)


def test_oof_file(art):
    oof = pd.read_csv(C.OOF_CSV)
    assert len(oof) == len(pd.read_csv(C.LUXURY_CLEAN))
    assert set(oof.flag) <= {"looks overpriced", "looks underpriced", "within range"}


@pytest.mark.parametrize("amount,expected", [(1_825_000, "₹18.25 lakh"), (12_000_000, "₹1.20 crore"),
                                             (50_000, "₹50 thousand")])
def test_inr_formatting(amount, expected):
    assert inr(amount) == expected


def test_price_check_verdicts(art):
    from vrv.predict import predict_with_range, price_check, to_frame
    est = predict_with_range(to_frame(CAR), art).iloc[0].predicted_price
    assert price_check(CAR, est, art)["verdict"] == "within range"
    assert price_check(CAR, est * 3, art)["verdict"] == "above range"
    low = price_check(CAR, est / 3, art)
    assert low["verdict"] == "below range" and low["share_of_listings_at_least_as_far"] < 0.05
    assert abs(price_check(CAR, est, art)["difference_pct"]) < 1e-6
    with pytest.raises(ValueError):
        price_check(CAR, 0, art)


def test_keep_projection_declines(art):
    from vrv.predict import keep_projection
    p = keep_projection(CAR, years=3, km_per_year=10000, art=art)
    assert list(p.years_from_now) == [0, 1, 2, 3]
    assert (np.diff(p.predicted_price) < 0).all()
    assert p.km_driven.iloc[-1] == CAR["km_driven"] + 30000


def test_exported_eval_matches_metrics():
    import json
    m = json.loads(C.METRICS_PATH.read_text())
    t = pd.read_csv(C.REPORTS / "test_predictions.csv")
    assert len(t) == m["test"]["overall"]["n"]
    assert abs(t.abs_error.mean() - m["test"]["overall"]["mae_inr"]["value"]) < 1
    assert abs(t.covered.mean() - m["conformal"]["test_coverage"]) < 1e-9


def test_budget_options_fit_budget_and_are_consistent(art):
    from vrv.predict import budget_options, supported_models
    opts = budget_options(30e5, 10_000, 3, art)
    assert len(opts) and (opts.buy_price <= 30e5).all()
    assert (opts.value_lost > 0).all() and (opts.price_after < opts.buy_price).all()
    cat = supported_models(art).set_index(["brand", "model"])
    for o in opts.itertuples():  # the youngest affordable age, within the data's span
        assert cat.loc[(o.brand, o.model), "min_age"] <= o.buy_age <= cat.loc[(o.brand, o.model), "max_age"]
    assert budget_options(1e5, art=art).empty
    with pytest.raises(ValueError):
        budget_options(0, art=art)


def test_price_grid_monotone(art):
    from vrv.predict import price_grid
    g = price_grid("BMW", "5 Series", art=art)
    z = g.pivot(index="km_driven", columns="vehicle_age", values="predicted_price")
    assert (z.diff(axis=1).iloc[:, 1:] < 0).all().all()  # older is cheaper at the same km
    assert (z.diff(axis=0).iloc[1:] < 0).all().all()     # more km is cheaper at the same age
    assert (g.range_low <= g.predicted_price).all() and (g.predicted_price <= g.range_high).all()


def test_range_is_price_banded_and_original_still_reproducible():
    import json

    import numpy as np
    import pandas as pd

    from vrv import config as C
    from vrv.predict import load_artifact, predict_with_range, range_q

    art = load_artifact()
    edges = np.asarray(art["range_band_edges_log"])
    lp = np.array([edges[0] - 1, edges[0] + 0.01, edges[1] + 1])
    assert list(range_q(lp, art)) == art["range_q_log_by_band"]
    assert (range_q(lp, art, original=True) == art["conformal_q_log"]).all()
    # every band's range is an 80% range, so it should be neither tiny nor huge
    assert all(0.15 < q < 0.4 for q in art["range_q_log_by_band"])
    # the saved test predictions are exactly what the original range gives (test scored once, not redone)
    t = pd.read_csv(C.REPORTS / "test_predictions.csv")
    pr = predict_with_range(t, art, original_range=True)
    assert np.allclose(pr.range_low, t.range_low) and np.allclose(pr.range_high, t.range_high)
    study = json.loads((C.REPORTS / "coverage_study.json").read_text())
    assert study["chosen"] == "cv_band" and "test" in study["note"]
    assert abs(study["methods"]["cv_band"]["coverage"] - 0.8) <= 0.02
