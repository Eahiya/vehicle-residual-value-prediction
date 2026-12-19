"""Exploratory analysis: 5 charts whose titles state the finding (numbers computed here).

Writes reports/analysis.json and reports/figures/*.html (+ .png when a browser is available).
The data are a cross-section of listings at one time: age effects compare different cars,
they are not a forecast of how any single car will lose value.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from vrv import config as C  # noqa: E402
from vrv import theme as T  # noqa: E402

N_BOOT = 1000
rng = np.random.default_rng(C.RANDOM_STATE)


def save(fig: go.Figure, name: str) -> None:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.write_html(C.FIGURES / f"{name}.html", include_plotlyjs="cdn")
    try:
        fig.write_image(C.FIGURES / f"{name}.png", width=1100, height=560, scale=1)
    except Exception as e:  # kaleido needs a Chrome binary
        print(f"PNG export skipped for {name}: {e}")


def design(df: pd.DataFrame, km_mode: str = "log") -> tuple[pd.DataFrame, list[str]]:
    """Hedonic regression design: model fixed effects + brand-specific age slopes + controls."""
    X = pd.DataFrame(index=df.index)
    X = X.join(pd.get_dummies(df["model_key"], prefix="m", dtype=float))  # model FE (no intercept)
    for b in sorted(df["brand"].unique()):
        X[f"age_x_{b}"] = (df["brand"] == b) * df["vehicle_age"]
    if km_mode == "log":
        X["log_km"] = np.log1p(df["km_driven"])
    else:
        X = X.join(pd.get_dummies(df["km_band"], prefix="kmb", dtype=float).drop(columns=f"kmb_{REF_BAND}"))
    X["diesel"] = (df["fuel_type"] == "Diesel").astype(float)
    X["automatic"] = (df["transmission_type"] == "Automatic").astype(float)
    X["dealer"] = (df["seller_type"] != "Individual").astype(float)
    return X, list(X.columns)


def ols(X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(X.to_numpy(), y, rcond=None)
    return beta


def boot_coefs(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Bootstrap resampling rows within model (keeps every model FE estimable)."""
    idx_by_g = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    out = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by_g])
        out.append(ols(X.iloc[idx], y[idx]))
    return np.array(out)


REF_BAND = "5–10k"
BANDS = [(-1, 5000, "<5k"), (5000, 10000, "5–10k"), (10000, 15000, "10–15k"), (15000, 1e9, "15k+")]


def main() -> None:
    lux = pd.read_csv(C.LUXURY_CLEAN)
    allc = pd.read_csv(C.ALL_CLEAN)
    results: dict = {"n_luxury": int(len(lux))}

    # Restrict regressions to brands with >= MIN_LISTINGS listings.
    bc = lux["brand"].value_counts()
    keep_brands = bc[bc >= C.MIN_LISTINGS].index
    d = lux[lux["brand"].isin(keep_brands)].copy()
    d["model_key"] = d["brand"] + " | " + d["model"]
    kpy = d["km_driven"] / d["vehicle_age"].clip(lower=1)
    d["km_band"] = pd.cut(kpy, [b[0] for b in BANDS] + [BANDS[-1][1]], labels=[b[2] for b in BANDS])
    y = np.log(d["selling_price"].to_numpy())
    groups = d["model_key"].to_numpy()
    results["regression_rows"] = int(len(d))
    results["regression_brands"] = {b: int(bc[b]) for b in keep_brands}

    # ---- Chart 1: brand value retention after controls
    X, cols = design(d, "log")
    beta = ols(X, y)
    B = boot_coefs(X, y, groups)
    rows = []
    for b in keep_brands:
        j = cols.index(f"age_x_{b}")
        pct = lambda s: 100 * (np.exp(s) - 1)  # noqa: E731
        lo, hi = np.percentile(pct(B[:, j]), [2.5, 97.5])
        rows.append({"brand": b, "listings": int(bc[b]), "annual_change_pct": float(pct(beta[j])),
                     "ci_low": float(lo), "ci_high": float(hi)})
    dep = pd.DataFrame(rows).sort_values("annual_change_pct", ascending=False)  # least negative first
    results["brand_annual_change"] = dep.to_dict(orient="records")
    best, worst = dep.iloc[0], dep.iloc[-1]
    title1 = (f"{best.brand} holds value best: about {abs(best.annual_change_pct):.1f}% lower asking price per "
              f"extra year of age vs {abs(worst.annual_change_pct):.1f}% for {worst.brand}"
              "<br><sup>Estimated from a regression controlling for model, km, fuel, gearbox and seller. "
              "Bars are 95% bootstrap intervals; wide ones mean little data.</sup>")
    fig = go.Figure()
    dd = dep.iloc[::-1]
    fig.add_trace(go.Scatter(
        x=dd.annual_change_pct, y=[f"{b} (n={n})" for b, n in zip(dd.brand, dd.listings, strict=False)],
        mode="markers", marker=dict(color=T.ACCENT, size=11, line=dict(color=T.SURFACE, width=2)),
        error_x=dict(type="data", symmetric=False, array=dd.ci_high - dd.annual_change_pct,
                     arrayminus=dd.annual_change_pct - dd.ci_low, color=T.CONTEXT, thickness=2, width=0),
        hovertemplate="%{y}<br>%{x:.1f}% per year<extra></extra>", showlegend=False))
    fig.update_xaxes(title="Estimated change in asking price per extra year of age (%)", ticksuffix="%")
    T.style(fig, title1, height=480)
    save(fig, "01_brand_value_retention")

    # ---- Chart 2: raw median by age, luxury vs mass market, indexed to age 2
    allc["segment"] = np.where(allc["brand"].isin(C.LUXURY_BRANDS), "Luxury", "Mass market")
    g = allc.groupby(["segment", "vehicle_age"]).selling_price.agg(["median", "size"]).reset_index()
    g = g[g["size"] >= C.MIN_LISTINGS]
    ages = sorted(set(g[g.segment == "Luxury"].vehicle_age) & set(g[g.segment == "Mass market"].vehicle_age))
    g = g[g.vehicle_age.isin(ages)]
    base_age = min(ages)
    idx = {}
    for s in ["Luxury", "Mass market"]:
        sub = g[g.segment == s].set_index("vehicle_age")
        idx[s] = 100 * sub["median"] / sub.loc[base_age, "median"]
    age10 = 10 if 10 in ages else max(ages)
    lux10, mass10 = float(idx["Luxury"][age10]), float(idx["Mass market"][age10])
    results["raw_index"] = {"base_age": int(base_age), "compare_age": int(age10),
                            "luxury_index": lux10, "mass_index": mass10,
                            "ages": [int(a) for a in ages],
                            "luxury_counts": {int(a): int(v) for a, v in g[g.segment == "Luxury"].set_index("vehicle_age")["size"].items()}}
    title2 = (f"A {age10}-year-old luxury listing asks {lux10:.0f}% of a {base_age}-year-old's median price; "
              f"mass-market cars keep {mass10:.0f}%<br><sup>Raw medians, not adjusted for model mix. "
              f"Ages with ≥{C.MIN_LISTINGS} listings in both segments. Different cars at one point in time.</sup>")
    fig = go.Figure()
    for s, col, w in [("Mass market", T.CONTEXT, 2), ("Luxury", T.ACCENT, 3)]:
        fig.add_trace(go.Scatter(x=idx[s].index, y=idx[s].values, mode="lines+markers", name=s,
                                 line=dict(color=col, width=w), marker=dict(size=8),
                                 hovertemplate=f"{s}<br>Age %{{x}} yrs: %{{y:.0f}}<extra></extra>"))
    fig.update_xaxes(title="Vehicle age (years)", dtick=1)
    fig.update_yaxes(title=f"Median asking price (age {base_age} = 100)")
    T.style(fig, title2)
    save(fig, "02_luxury_vs_mass_raw_index")

    # ---- Chart 3: km-per-year bands, adjusted
    X3, cols3 = design(d.dropna(subset=["km_band"]), "band")
    y3 = np.log(d.dropna(subset=["km_band"])["selling_price"].to_numpy())
    b3 = ols(X3, y3)
    B3 = boot_coefs(X3, y3, d.dropna(subset=["km_band"])["model_key"].to_numpy())
    band_rows = []
    for _, _, lab in BANDS:
        n = int((d["km_band"] == lab).sum())
        if lab == REF_BAND:
            band_rows.append({"band": lab, "n": n, "effect_pct": 0.0, "ci_low": 0.0, "ci_high": 0.0})
            continue
        j = cols3.index(f"kmb_{lab}")
        e = 100 * (np.exp(B3[:, j]) - 1)
        band_rows.append({"band": lab, "n": n, "effect_pct": float(100 * (np.exp(b3[j]) - 1)),
                          "ci_low": float(np.percentile(e, 2.5)), "ci_high": float(np.percentile(e, 97.5))})
    bands = pd.DataFrame(band_rows)
    results["km_band_effects"] = bands.to_dict(orient="records")
    results["log_km_coef_pct_per_doubling"] = float(100 * (2 ** beta[cols.index("log_km")] - 1))
    high = bands[bands.band == "15k+"].iloc[0]
    low = bands[bands.band == "<5k"].iloc[0]
    def sig(r):
        return " (interval includes zero)" if r.ci_low <= 0 <= r.ci_high else ""
    title3 = (f"Lightly driven cars (<5k km/yr) ask {abs(low.effect_pct):.0f}% {'more' if low.effect_pct > 0 else 'less'} "
              f"than 5–10k km/yr cars{sig(low)}; heavily driven ones (15k+) ask {abs(high.effect_pct):.0f}% "
              f"{'less' if high.effect_pct < 0 else 'more'}{sig(high)}<br><sup>Same model and age, regression-adjusted; "
              "95% bootstrap intervals. Kilometres per year of age.</sup>")
    fig = go.Figure(go.Bar(
        x=[f"{r.band}<br>n={r.n}" for r in bands.itertuples()], y=bands.effect_pct,
        marker=dict(color=[T.CONTEXT if b == REF_BAND else T.ACCENT for b in bands.band], cornerradius=4),
        error_y=dict(type="data", symmetric=False, array=bands.ci_high - bands.effect_pct,
                     arrayminus=bands.effect_pct - bands.ci_low, color=T.MUTED, thickness=2, width=6),
        hovertemplate="%{x}<br>%{y:.1f}% vs 5–10k km/yr<extra></extra>"))
    fig.update_yaxes(title="Asking price vs 5–10k km/yr (%)", ticksuffix="%")
    fig.update_xaxes(title="Kilometres driven per year of age")
    T.style(fig, title3)
    save(fig, "03_km_per_year_effect")

    # ---- Chart 4: model mix
    mc = lux.groupby(["brand", "model"]).size().sort_values(ascending=False).reset_index(name="n")
    top5_share = 100 * mc.head(5).n.sum() / len(lux)
    n_models = len(mc)
    n_small = int((mc.n < C.MIN_LISTINGS).sum())
    rows_small = int(mc[mc.n < C.MIN_LISTINGS].n.sum())
    results["model_mix"] = {"top5_share_pct": float(top5_share), "n_models": int(n_models),
                            "models_below_min": n_small, "rows_in_small_models": rows_small,
                            "models_at_or_above_min": int(n_models - n_small)}
    title4 = (f"Five models make up {top5_share:.0f}% of luxury listings; {n_small} of {n_models} models have "
              f"fewer than {C.MIN_LISTINGS} listings<br><sup>Models below {C.MIN_LISTINGS} listings (gray) are hidden "
              "from model-level results in the app.</sup>")
    m = mc.head(25).iloc[::-1]
    fig = go.Figure(go.Bar(
        y=m.brand + " " + m.model, x=m.n, orientation="h",
        marker=dict(color=[T.ACCENT if n >= C.MIN_LISTINGS else T.CONTEXT for n in m.n], cornerradius=4),
        hovertemplate="%{y}: %{x} listings<extra></extra>"))
    fig.add_vline(x=C.MIN_LISTINGS, line=dict(color=T.MUTED, dash="dot", width=1))
    fig.update_xaxes(title="Listings")
    T.style(fig, title4, height=640)
    save(fig, "04_model_mix")

    # ---- Chart 5: adjusted premiums for fuel, gearbox, seller
    eff = []
    for name, lab in [("dealer", "Dealer vs individual seller"), ("automatic", "Automatic vs manual"),
                      ("diesel", "Diesel vs petrol")]:
        j = cols.index(name)
        e = 100 * (np.exp(B[:, j]) - 1)
        n1 = int(X[name].sum())
        eff.append({"effect": lab, "pct": float(100 * (np.exp(beta[j]) - 1)), "ci_low": float(np.percentile(e, 2.5)),
                    "ci_high": float(np.percentile(e, 97.5)), "n_with": n1, "n_without": int(len(X) - n1)})
    eff = pd.DataFrame(eff)
    results["attribute_effects"] = eff.to_dict(orient="records")
    dealer = eff.iloc[0]
    crosses = dealer.ci_low < 0 < dealer.ci_high
    title5 = ("Once model, age and km are fixed, dealer listings ask about "
              f"{abs(dealer.pct):.0f}% {'less' if dealer.pct < 0 else 'more'} than individuals"
              + (" — but the interval includes zero" if crosses else "")
              + "<br><sup>Regression-adjusted differences with 95% bootstrap intervals. Manual and petrol "
              "luxury listings are rare, so those intervals are wide.</sup>")
    fig = go.Figure(go.Scatter(
        x=eff.pct, y=[f"{r.effect}<br>({r.n_with} vs {r.n_without})" for r in eff.itertuples()], mode="markers",
        marker=dict(color=T.ACCENT, size=11, line=dict(color=T.SURFACE, width=2)),
        error_x=dict(type="data", symmetric=False, array=eff.ci_high - eff.pct, arrayminus=eff.pct - eff.ci_low,
                     color=T.CONTEXT, thickness=2, width=0),
        hovertemplate="%{y}<br>%{x:+.1f}%<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=T.MUTED, width=1))
    fig.update_xaxes(title="Adjusted difference in asking price (%)", ticksuffix="%")
    T.style(fig, title5, height=420)
    save(fig, "05_attribute_effects")

    results["chart_titles"] = {k: v.split("<br>")[0] for k, v in
                               zip(["01", "02", "03", "04", "05"], [title1, title2, title3, title4, title5], strict=False)}
    (C.REPORTS / "analysis.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results["chart_titles"], indent=2))
    print(dep.to_string(), "\n", bands.to_string(), "\n", eff.to_string())


if __name__ == "__main__":
    main()
