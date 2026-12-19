"""FastAPI service: POST /predict and GET /health.

Run: uvicorn api.main:app --port 8000
"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from vrv import __version__
from vrv import config as C
from vrv.predict import coverage_caveat, explain, load_artifact, predict_with_range, to_frame

app = FastAPI(
    title="Luxury Vehicle Residual Value API",
    version=__version__,
    description=("Estimates the online ASKING price of a used luxury car in India from historical "
                 "CarDekho listings (no collection date; prices may be out of date). Not a sale price "
                 "and not a forecast."),
)


class CarIn(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "brand": "BMW", "model": "5 Series", "vehicle_age": 5, "km_driven": 45000,
        "seller_type": "Dealer", "fuel_type": "Diesel", "transmission_type": "Automatic",
        "mileage": 18.0, "engine": 1995, "max_power": 190.0, "seats": 5}})

    brand: str = Field(min_length=1, max_length=40)
    model: str = Field(min_length=1, max_length=60)
    vehicle_age: int = Field(ge=0, le=25, description="Age in years")
    km_driven: int = Field(ge=0, le=500_000)
    seller_type: Literal["Dealer", "Individual", "Trustmark Dealer"]
    fuel_type: Literal["Diesel", "Petrol"]
    transmission_type: Literal["Automatic", "Manual"]
    mileage: float = Field(ge=2, le=40, description="Fuel efficiency, km per litre")
    engine: int = Field(ge=600, le=8000, description="Engine size, cc")
    max_power: float = Field(ge=30, le=1000, description="Maximum power, bhp")
    seats: int = Field(ge=2, le=10)

    @model_validator(mode="after")
    def km_per_year_plausible(self):
        if self.km_driven / max(self.vehicle_age, 1) > 100_000:
            raise ValueError("km_driven is implausible for this age (over 100,000 km per year)")
        return self


class PredictionOut(BaseModel):
    predicted_price_inr: float
    range_low_inr: float
    range_high_inr: float
    range_level: float
    model_listings_in_data: int
    model_name: str
    shap_log_contributions: dict[str, float]
    caveats: list[str]


CAVEATS = [
    "Estimates online asking prices from listings, not confirmed sale prices.",
    "The source data has no collection date, so prices may be out of date.",
    "SHAP values describe how the model uses each input; they do not prove cause and effect.",
]


@app.get("/health")
def health() -> dict:
    art = load_artifact()
    return {"status": "ok", "version": __version__, "model": art["model_name"],
            "trained_utc": art["trained_utc"], "supported_models": len(art["catalogue"])}


@app.get("/models")
def models() -> list[dict]:
    """Supported models (at least 20 listings) with the typical specification used as defaults."""
    keep = ["brand", "model", "listings", "min_age", "max_age", "median_km_per_year", "engine", "max_power",
            "mileage", "seats", "fuel_types", "transmission_types"]
    return [{k: r[k] for k in keep} for r in load_artifact()["catalogue"]]


@app.post("/predict", response_model=PredictionOut)
def predict(car: CarIn) -> PredictionOut:
    art = load_artifact()
    supported = {(r["brand"], r["model"]): r for r in art["catalogue"]}
    key = (car.brand, car.model)
    if key not in supported:
        raise HTTPException(
            status_code=422,
            detail={"error": f"Unsupported model '{car.brand} {car.model}'. Only models with at least "
                             f"{C.MIN_LISTINGS} listings are supported.",
                    "supported": [f"{b} {m}" for b, m in supported]})
    X = to_frame(car.model_dump())
    pr = predict_with_range(X, art).iloc[0]
    contrib = explain(X, art).iloc[0].drop("base_value").to_dict()
    return PredictionOut(
        predicted_price_inr=round(float(pr.predicted_price), 0),
        range_low_inr=round(float(pr.range_low), 0), range_high_inr=round(float(pr.range_high), 0),
        range_level=art["conformal_level"], model_listings_in_data=supported[key]["listings"],
        model_name=art["model_name"],
        shap_log_contributions={k: round(float(v), 4) for k, v in contrib.items()},
        caveats=CAVEATS + [coverage_caveat()],
    )
