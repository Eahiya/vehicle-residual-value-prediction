import pytest
from fastapi.testclient import TestClient

from vrv import config as C

pytestmark = pytest.mark.skipif(not C.MODEL_PATH.exists(), reason="model not trained")

CAR = dict(brand="BMW", model="5 Series", vehicle_age=5, km_driven=45000, seller_type="Dealer",
           fuel_type="Diesel", transmission_type="Automatic", mileage=18.0, engine=1995, max_power=190.0, seats=5)


@pytest.fixture(scope="module")
def client():
    from api.main import app
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_ok(client):
    r = client.post("/predict", json=CAR)
    assert r.status_code == 200
    body = r.json()
    assert body["range_low_inr"] < body["predicted_price_inr"] < body["range_high_inr"]
    assert set(body["shap_log_contributions"]) == set(C.FEATURES)
    assert any("asking prices" in c for c in body["caveats"])


@pytest.mark.parametrize("change", [
    dict(vehicle_age=-1), dict(seats=0), dict(fuel_type="Steam"), dict(km_driven=-5),
    dict(vehicle_age=1, km_driven=400_000), dict(extra_field=1), dict(brand="Ferrari", model="GTC4Lusso"),
])
def test_predict_rejects_bad_input(client, change):
    assert client.post("/predict", json={**CAR, **change}).status_code == 422


def test_predict_missing_field(client):
    body = dict(CAR)
    body.pop("engine")
    assert client.post("/predict", json=body).status_code == 422


def test_models_endpoint(client):
    r = client.get("/models")
    assert r.status_code == 200
    rows = r.json()
    assert rows and all(x["listings"] >= C.MIN_LISTINGS for x in rows)
    assert {"brand", "model", "min_age", "max_age"} <= set(rows[0])


def test_predict_batch(client):
    r = client.post("/predict/batch", json={"cars": [CAR, {**CAR, "model": "3 Series", "vehicle_age": 8}]})
    assert r.status_code == 200
    out = r.json()
    assert len(out) == 2 and out[0]["predicted_price_inr"] > out[1]["predicted_price_inr"]


def test_predict_batch_rejects_unsupported_and_empty(client):
    assert client.post("/predict/batch", json={"cars": []}).status_code == 422
    bad = {**CAR, "brand": "Ferrari", "model": "GTC4Lusso"}
    assert client.post("/predict/batch", json={"cars": [CAR, bad]}).status_code == 422


@pytest.mark.parametrize("ask,verdict", [(1e5, "below range"), (5e7, "above range")])
def test_price_check(client, ask, verdict):
    r = client.post("/price-check", json={"car": CAR, "asking_price_inr": ask})
    assert r.status_code == 200 and r.json()["verdict"] == verdict


def test_price_check_validation(client):
    assert client.post("/price-check", json={"car": CAR, "asking_price_inr": -5}).status_code == 422


def test_value_curve_endpoint(client):
    r = client.get("/value-curve", params={"brand": "Audi", "model": "A4", "km_per_year": 9000})
    assert r.status_code == 200
    prices = [p["predicted_price"] for p in r.json()["points"]]
    assert len(prices) > 2 and prices == sorted(prices, reverse=True)
    assert client.get("/value-curve", params={"brand": "Audi", "model": "R8"}).status_code == 422


def test_budget_endpoint(client):
    r = client.get("/budget", params={"budget_inr": 3_000_000, "km_per_year": 10_000, "years_to_keep": 3})
    assert r.status_code == 200
    opts = r.json()["options"]
    assert opts and all(o["buy_price"] <= 3_000_000 for o in opts)
    assert client.get("/budget", params={"budget_inr": 200_000}).json()["options"] == []
    assert client.get("/budget", params={"budget_inr": 0}).status_code == 422
    assert client.get("/budget", params={"budget_inr": 3e6, "years_to_keep": 9}).status_code == 422
