"""Central configuration: paths, brand lists, cleaning rules and constants."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "cardekho_dataset.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
ALL_CLEAN = PROCESSED_DIR / "all_cars_clean.csv"
LUXURY_CLEAN = PROCESSED_DIR / "luxury_clean.csv"
SPLITS_CSV = PROCESSED_DIR / "luxury_splits.csv"
OOF_CSV = PROCESSED_DIR / "luxury_oof_predictions.csv"
REMOVAL_LOG = ROOT / "reports" / "cleaning_log.json"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"
MODEL_PATH = MODELS / "model.joblib"
METRICS_PATH = REPORTS / "metrics.json"

SOURCE_URL = (
    "https://github.com/manishkr1754/CarDekho_Used_Car_Price_Prediction"
)

RANDOM_STATE = 42
MIN_LISTINGS = 20  # results for groups smaller than this are hidden

# Brands treated as "luxury". Spelling variants are merged first (BRAND_ALIASES).
LUXURY_BRANDS = [
    "BMW", "Mercedes-Benz", "Audi", "Jaguar", "Land Rover", "Porsche", "Volvo",
    "Mini", "Lexus", "Bentley", "Maserati", "Ferrari", "Rolls-Royce",
]
BRAND_ALIASES = {
    "Mercedes-AMG": "Mercedes-Benz",
    "ISUZU": "Isuzu",
}
# (brand, raw model) -> readable model name. Raw names were checked by hand:
# BMW models are bare series numbers; Land Rover's model column only says "Rover"
# (Range Rover / Discovery variant is not recorded); Volvo "XC" has no number.
MODEL_RENAMES = {
    ("BMW", "3"): "3 Series",
    ("BMW", "5"): "5 Series",
    ("BMW", "6"): "6 Series",
    ("BMW", "7"): "7 Series",
    ("Mercedes-Benz", "C"): "C-Class",  # from the merged "Mercedes-AMG C" row
    ("Land Rover", "Rover"): "Rover (variant not recorded)",
    ("Volvo", "XC"): "XC (number not recorded)",
}

# Written rules for impossible / implausible values (applied in vrv.data.clean).
CLEANING_RULES = {
    "price_positive": "selling_price must be > 0",
    "age_range": "vehicle_age must be between 0 and 40 years",
    "km_nonneg": "km_driven must be >= 0",
    "km_per_year": "km_driven / max(vehicle_age, 1) must be <= 100,000 km per year "
                   "(about 275 km every day; higher is almost certainly a typo)",
    "km_total": "km_driven must be <= 1,000,000",
    "seats_range": "seats must be between 2 and 10 (0 seats is impossible)",
    "engine_range": "engine must be between 600 and 8,000 cc",
    "power_range": "max_power must be between 30 and 1,000 bhp",
    "mileage_range": "mileage (fuel efficiency) must be between 2 and 40 km/l (or km/kg)",
}

TARGET = "selling_price"
NUMERIC_FEATURES = ["vehicle_age", "km_driven", "mileage", "engine", "max_power", "seats"]
CATEGORICAL_FEATURES = ["brand", "model", "seller_type", "fuel_type", "transmission_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LAKH = 100_000
CRORE = 10_000_000
