"""Planning helpers built on the saved model: loan maths, cost of ownership and upgrade gaps.

Loan terms and running costs are always supplied by the user; the only modelled number is the
car's estimated asking price, which is cross-sectional (what older listings ask in the same data),
not a forecast.
"""
from __future__ import annotations

import pandas as pd

from vrv.predict import keep_projection, load_artifact, value_curve


def emi(principal: float, annual_rate_pct: float, months: int) -> float:
    """Equal monthly instalment for a standard reducing-balance loan."""
    if months <= 0:
        raise ValueError("months must be positive")
    if principal <= 0:
        return 0.0
    r = annual_rate_pct / 1200
    if r == 0:
        return principal / months
    f = (1 + r) ** months
    return principal * r * f / (f - 1)


def loan_balance(principal: float, annual_rate_pct: float, months: int, paid: int) -> float:
    """Outstanding balance after `paid` instalments (zero once the loan is repaid)."""
    paid = min(max(paid, 0), months)
    if principal <= 0 or paid >= months:
        return 0.0
    r = annual_rate_pct / 1200
    if r == 0:
        return principal * (1 - paid / months)
    e = emi(principal, annual_rate_pct, months)
    f = (1 + r) ** paid
    return max(principal * f - e * (f - 1) / r, 0.0)


def ownership_cost(car: dict, purchase_price: float, down_payment: float, annual_rate_pct: float,
                   months: int, years: int = 3, km_per_year: float = 10_000,
                   running_cost_per_year: float = 0.0, art: dict | None = None) -> pd.DataFrame:
    """Year-by-year cash paid, loan balance, estimated value and equity for one car.

    `net_cost_if_sold` is what owning the car would have cost by that year if it were sold at the
    estimated asking price and the loan cleared: cash paid + loan still owed - estimated value.
    """
    if purchase_price <= 0:
        raise ValueError("purchase_price must be positive")
    if not 0 <= down_payment <= purchase_price:
        raise ValueError("down_payment must be between 0 and the purchase price")
    art = art or load_artifact()
    principal = purchase_price - down_payment
    instalment = emi(principal, annual_rate_pct, months) if principal > 0 else 0.0
    proj = keep_projection(car, years=years, km_per_year=km_per_year, art=art)
    rows = []
    for p in proj.itertuples():
        k = int(p.years_from_now)
        n_paid = min(12 * k, months) if principal > 0 else 0
        emis_paid = instalment * n_paid
        balance = loan_balance(principal, annual_rate_pct, months, 12 * k)
        interest = emis_paid - (principal - balance)
        running = running_cost_per_year * k
        cash = down_payment + emis_paid + running
        rows.append({
            "years_from_now": k, "vehicle_age": int(p.vehicle_age), "km_driven": int(p.km_driven),
            "estimated_value": float(p.predicted_price), "range_low": float(p.range_low),
            "range_high": float(p.range_high), "loan_balance": balance, "equity": float(p.predicted_price) - balance,
            "cash_paid": cash, "interest_paid": interest, "running_costs": running,
            "net_cost_if_sold": cash + balance - float(p.predicted_price),
        })
    out = pd.DataFrame(rows)
    out.attrs["emi"] = instalment
    out.attrs["principal"] = principal
    return out


def upgrade_plan(current_car: dict, target_brand: str, target_model: str, target_age: int,
                 years: int = 3, km_per_year: float = 10_000, art: dict | None = None) -> pd.DataFrame:
    """Money needed to move from the current car to a target model at a chosen age, now and if you wait.

    The target's price depends only on its age in this cross-sectional model, so it stays the same
    whenever you buy it; the gap grows as your own car ages. Not a forecast of future prices.
    """
    art = art or load_artifact()
    target = value_curve(target_brand, target_model, km_per_year, ages=[target_age], art=art).iloc[0]
    mine = keep_projection(current_car, years=years, km_per_year=km_per_year, art=art)
    out = pd.DataFrame({
        "years_from_now": mine.years_from_now.values,
        "your_car_value": mine.predicted_price.values,
        "your_car_low": mine.range_low.values,
        "your_car_high": mine.range_high.values,
        "target_price": float(target.predicted_price),
        "target_low": float(target.range_low),
        "target_high": float(target.range_high),
    })
    out["gap"] = out.target_price - out.your_car_value
    out["extra_vs_now"] = out.gap - out.gap.iloc[0]
    return out


def guess_pool(oof: pd.DataFrame, min_listings: int = 20) -> pd.DataFrame:
    """Real listings usable in the price-guessing game: models with enough listings only."""
    return oof[oof.model_listings >= min_listings].reset_index(drop=True)


def abs_pct_error(estimate: float, actual: float) -> float:
    """Absolute percentage error of an estimate against the actual asking price."""
    return float(abs(estimate / actual - 1) * 100)
