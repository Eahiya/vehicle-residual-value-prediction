import pandas as pd
import pytest

from vrv import config as C
from vrv.plan import abs_pct_error, emi, guess_pool, loan_balance, ownership_cost, upgrade_plan

CAR = dict(brand="BMW", model="5 Series", vehicle_age=5, km_driven=50000, seller_type="Dealer", fuel_type="Diesel",
           transmission_type="Automatic", mileage=18.0, engine=1995, max_power=190.0, seats=5)


def test_emi_matches_reference_and_zero_rate():
    assert emi(1_000_000, 10, 60) == pytest.approx(21247.04, abs=0.01)
    assert emi(600_000, 0, 60) == pytest.approx(10_000)
    assert emi(0, 10, 60) == 0.0
    with pytest.raises(ValueError):
        emi(1_000, 10, 0)


def test_loan_balance_runs_down_to_zero():
    bal = [loan_balance(1_000_000, 9.5, 60, m) for m in range(0, 61, 12)]
    assert bal[0] == pytest.approx(1_000_000)
    assert all(a > b for a, b in zip(bal, bal[1:], strict=False))
    assert bal[-1] == 0.0
    assert loan_balance(1_000_000, 0, 60, 30) == pytest.approx(500_000)


def test_ownership_cost_adds_up():
    oc = ownership_cost(CAR, 30e5, 6e5, 9.5, 60, years=5, km_per_year=10_000, running_cost_per_year=1.5e5)
    assert len(oc) == 6 and oc.loan_balance.iloc[-1] == 0.0
    total_interest = oc.attrs["emi"] * 60 - 24e5
    assert oc.interest_paid.iloc[-1] == pytest.approx(total_interest)
    last = oc.iloc[-1]
    assert last.net_cost_if_sold == pytest.approx(last.cash_paid - last.estimated_value)
    assert (oc.estimated_value.diff().dropna() < 0).all()
    with pytest.raises(ValueError):
        ownership_cost(CAR, 30e5, 40e5, 9.5, 60)


def test_upgrade_gap_grows_while_target_price_fixed():
    up = upgrade_plan(CAR, "BMW", "X5", 4, years=3)
    assert up.target_price.nunique() == 1
    assert (up.gap.diff().dropna() > 0).all() and up.extra_vs_now.iloc[0] == 0


def test_guess_pool_only_supported_models():
    pool = guess_pool(pd.read_csv(C.OOF_CSV))
    assert len(pool) > 0 and (pool.model_listings >= 20).all()
    assert abs_pct_error(110, 100) == pytest.approx(10)
