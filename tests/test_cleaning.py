import pandas as pd
import pytest

from vrv import config as C
from vrv.data import clean, luxury_subset, standardise_names


def row(**kw):
    base = dict(car_name="BMW 5", brand="BMW", model="5", vehicle_age=5, km_driven=50000,
                seller_type="Dealer", fuel_type="Diesel", transmission_type="Automatic",
                mileage=18.0, engine=1995, max_power=190.0, seats=5, selling_price=3_000_000)
    base.update(kw)
    return base


def frame(rows):
    df = pd.DataFrame(rows)
    df.insert(0, "Unnamed: 0", range(len(df)))
    return df


def test_index_column_dropped_and_duplicates_removed():
    raw = frame([row(), row(), row(vehicle_age=6)])  # index col differs, rest identical for first two
    out, log = clean(raw)
    assert "Unnamed: 0" not in out.columns
    assert len(out) == 2
    assert log["steps"][1] == {"step": "drop_exact_duplicates", "removed": 1}


@pytest.mark.parametrize("bad", [
    dict(seats=0), dict(km_driven=1_325_000), dict(vehicle_age=2, km_driven=300_000),
    dict(selling_price=0), dict(engine=100), dict(max_power=5.0), dict(mileage=0.0), dict(vehicle_age=-1),
])
def test_impossible_values_removed_and_logged(bad):
    out, log = clean(frame([row(), row(**bad)]))
    assert len(out) == 1
    assert log["rule_removed_total"] == 1
    assert len(log["removed_rows"]) == 1 and log["removed_rows"][0]["rules_broken"]


def test_brand_alias_and_model_renames():
    df = standardise_names(pd.DataFrame([row(brand="Mercedes-AMG", model="C"), row(model="3"),
                                         row(brand="Land Rover", model="Rover")]))
    assert df.brand.tolist() == ["Mercedes-Benz", "BMW", "Land Rover"]
    assert df.model.tolist() == ["C-Class", "3 Series", "Rover (variant not recorded)"]


def test_luxury_subset_only_luxury_brands():
    df = pd.DataFrame([row(), row(brand="Maruti", model="Alto")])
    assert luxury_subset(df).brand.tolist() == ["BMW"]


@pytest.mark.skipif(not C.LUXURY_CLEAN.exists(), reason="processed data not built")
def test_processed_luxury_file_is_clean():
    lux = pd.read_csv(C.LUXURY_CLEAN)
    assert set(lux.brand) <= set(C.LUXURY_BRANDS)
    assert not lux.duplicated().any()
    assert "Mercedes-AMG" not in set(lux.brand)
    assert (lux.km_driven / lux.vehicle_age.clip(lower=1) <= 100_000).all()
    assert lux.seats.between(2, 10).all()
