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
