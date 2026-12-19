"""Repeatable cleaning pipeline with a log of every row removed."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from vrv import config as C

EXPECTED_COLUMNS = [
    "car_name", "brand", "model", "vehicle_age", "km_driven", "seller_type", "fuel_type",
    "transmission_type", "mileage", "engine", "max_power", "seats", "selling_price",
]


def load_raw(path: Path | str = C.RAW_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def standardise_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["car_name", "brand", "model", "seller_type", "fuel_type", "transmission_type"]:
        df[col] = df[col].astype(str).str.strip()
    df["brand"] = df["brand"].replace(C.BRAND_ALIASES)
    df["model"] = [
        C.MODEL_RENAMES.get((b, m), m) for b, m in zip(df["brand"], df["model"], strict=False)
    ]
    return df


def rule_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Each mask is True for rows that BREAK the rule."""
    km_per_year = df["km_driven"] / df["vehicle_age"].clip(lower=1)
    return {
        "price_positive": ~(df["selling_price"] > 0),
        "age_range": ~df["vehicle_age"].between(0, 40),
        "km_nonneg": ~(df["km_driven"] >= 0),
        "km_per_year": ~(km_per_year <= 100_000),
        "km_total": ~(df["km_driven"] <= 1_000_000),
        "seats_range": ~df["seats"].between(2, 10),
        "engine_range": ~df["engine"].between(600, 8000),
        "power_range": ~df["max_power"].between(30, 1000),
        "mileage_range": ~df["mileage"].between(2, 40),
    }


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (clean dataframe of ALL brands, log).

    Order: drop index column -> standardise names -> drop exact duplicates ->
    drop rows breaking written rules. Duplicates are removed before any split.
    """
    log: dict = {"raw_rows": int(len(raw)), "steps": []}
    missing = [c for c in EXPECTED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    df = raw[EXPECTED_COLUMNS].copy()  # drops the unnamed index column
    na = int(df.isna().any(axis=1).sum())
    df = df.dropna()
    log["steps"].append({"step": "drop_rows_with_missing_values", "removed": na})

    df = standardise_names(df)

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log["steps"].append({"step": "drop_exact_duplicates", "removed": int(before - len(df))})

    masks = rule_masks(df)
    removed_rows = []
    any_bad = pd.Series(False, index=df.index)
    for name, m in masks.items():
        n = int(m.sum())
        log["steps"].append({"step": f"rule:{name}", "rule": C.CLEANING_RULES[name],
                             "rows_breaking_rule": n})
        any_bad |= m
    for idx in df.index[any_bad]:
        row = df.loc[idx]
        removed_rows.append({
            "car_name": row["car_name"], "brand": row["brand"],
            "vehicle_age": int(row["vehicle_age"]), "km_driven": int(row["km_driven"]),
            "seats": int(row["seats"]), "selling_price": int(row["selling_price"]),
            "rules_broken": [n for n, m in masks.items() if bool(m.loc[idx])],
        })
    df = df.loc[~any_bad].reset_index(drop=True)
    log["rule_removed_total"] = int(any_bad.sum())
    log["removed_rows"] = removed_rows
    log["clean_rows_all_brands"] = int(len(df))
    return df, log


def luxury_subset(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["brand"].isin(C.LUXURY_BRANDS)].reset_index(drop=True)


def run_pipeline(raw_path: Path | str = C.RAW_CSV) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw = load_raw(raw_path)
    clean_all, log = clean(raw)
    lux = luxury_subset(clean_all)
    log["luxury_rows"] = int(len(lux))
    log["luxury_rows_by_brand"] = {k: int(v) for k, v in lux["brand"].value_counts().items()}
    # Luxury count after dedup but before rules, for the "about 1,140" check
    dedup = standardise_names(raw[EXPECTED_COLUMNS].dropna()).drop_duplicates()
    log["luxury_rows_after_dedup_before_rules"] = int(dedup["brand"].isin(C.LUXURY_BRANDS).sum())
    return clean_all, lux, log


def save_outputs(clean_all: pd.DataFrame, lux: pd.DataFrame, log: dict) -> None:
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    C.REPORTS.mkdir(parents=True, exist_ok=True)
    clean_all.to_csv(C.ALL_CLEAN, index=False)
    lux.to_csv(C.LUXURY_CLEAN, index=False)
    C.REMOVAL_LOG.write_text(json.dumps(log, indent=2))
