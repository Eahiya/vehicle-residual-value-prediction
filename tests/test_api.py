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
