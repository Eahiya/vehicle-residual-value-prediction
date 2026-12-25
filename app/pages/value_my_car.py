import datetime as dt

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app import ui
from vrv import theme as T
from vrv.predict import coverage_caveat, explain, keep_projection, predict_with_range, similar_listings, to_frame
from vrv.report_pdf import valuation_pdf

ui.setup("Value my car", "Get an estimated asking price with a likely range, and see which details move it most.")

left, right = st.columns([1, 1.25], gap="large")
with left:
    car, r, warnings = ui.car_form("vmc", from_link=True)
choice = ui.model_label(r)
if any(w.startswith("ERROR") for w in warnings):
    st.error("That is more than 100,000 km per year, which the cleaning rules treat as impossible. "
             "Check the kilometres.")
    st.stop()

art = ui.artifact()
X = to_frame(car)
pr = predict_with_range(X, art).iloc[0]
sv = explain(X, art).iloc[0]

with right:
    st.markdown(f'<div class="vr-sub">Estimated asking price for a {car["vehicle_age"]}-year-old {choice}</div>'
                f'<div class="vr-price">{ui.inr(pr.predicted_price)}</div>'
                f'<div class="vr-sub">80% range {ui.inr(pr.range_low)} to {ui.inr(pr.range_high)}'
                f', based on {r["listings"]} listings of this model</div>', unsafe_allow_html=True)
    ui.range_bar(pr.range_low, pr.predicted_price, pr.range_high)
    ui.shortlist_button(car, pr.predicted_price, pr.range_low, pr.range_high, key="vmc_add")
    ui.share_link(car)
    for w in warnings:
        st.warning(w)
    ui.note(coverage_caveat())

    st.subheader("What moved this estimate")
    ui.plot(ui.shap_chart(sv))
    ui.note(f"Starting point: {ui.inr(float(np.exp(sv.base_value)))}, the model's average across luxury training "
            "cars. Each bar is a SHAP value: how far that input moved this estimate, in percent, compared with "
            "that average. SHAP describes how the model uses the inputs; it does not prove that changing one "
            "would change the price.")

st.subheader("If you keep it")
k1, k2 = st.columns([1, 2], gap="large")
with k1:
    default_kpy = int(round(car["km_driven"] / max(car["vehicle_age"], 1), -2)) or int(r["median_km_per_year"])
    kpy = st.slider("Kilometres you expect to drive per year", 0, 40000, min(default_kpy, 40000), step=500,
                    key="keep_kpy")
    years = st.radio("Years ahead", [1, 2, 3], index=2, horizontal=True, key="keep_years")
proj = keep_projection(car, years=years, km_per_year=kpy, art=art)
with k2:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(proj.years_from_now) + list(proj.years_from_now[::-1]),
                             y=list(proj.range_high / 1e5) + list(proj.range_low[::-1] / 1e5), mode="lines", fill="toself",
                             fillcolor=T.ACCENT_FILL, line=dict(width=0), hoverinfo="skip",
                             name="80% range"))
    fig.add_trace(go.Scatter(x=proj.years_from_now, y=proj.predicted_price / 1e5, mode="lines+markers",
                             line=dict(color=T.ACCENT, width=3), marker=dict(size=8), name="Estimate",
                             customdata=[[ui.inr(p), f"{c:+.0f}%"] for p, c in
                                         zip(proj.predicted_price, proj.change_vs_now_pct, strict=False)],
                             hovertemplate="In %{x} yr: %{customdata[0]} (%{customdata[1]})<extra></extra>"))
    fig.update_xaxes(title="Years from now", dtick=1)
    fig.update_yaxes(title="Estimated asking price (₹ lakh)")
    T.style(fig, height=300)
    ui.plot(fig)
last = proj.iloc[-1]
ui.note(f"In {years} year{'s' if years > 1 else ''}, with about {kpy:,} km a year, a car like this would be "
        f"estimated at {ui.inr(last.predicted_price)} ({last.change_vs_now_pct:+.0f}%). This is what similar "
        "older listings ask in the same data, not a forecast: market prices, taxes and fuel rules change over time.")

st.subheader("Similar listings in the data")
sim = similar_listings(r["brand"], r["model"], car["vehicle_age"], max_rows=10)
if sim.empty:
    st.info(f"No {choice} listings within a year of age {car['vehicle_age']}. Try an age between {r['min_age']} "
            f"and {r['max_age']}.")
else:
    st.dataframe(sim.assign(**{"Asking price": sim.selling_price.map(ui.inr)})[
        ["vehicle_age", "km_driven", "fuel_type", "transmission_type", "seller_type", "Asking price"]].rename(
        columns={"vehicle_age": "Age", "km_driven": "Km", "fuel_type": "Fuel", "transmission_type": "Gearbox",
                 "seller_type": "Seller"}), hide_index=True, width="stretch",
        column_config={"Km": st.column_config.NumberColumn(format="%d")})
    ui.note(f"Up to 10 historical {choice} listings aged {max(car['vehicle_age'] - 1, 0)} to "
            f"{car['vehicle_age'] + 1} years, closest age first. These are past asking prices, not live offers, "
            "and differ in trim and condition.")

contrib = (np.exp(sv.drop("base_value")) - 1) * 100
report = "\n".join([
    f"# Valuation report: {car['vehicle_age']}-year-old {choice}",
    f"Generated {dt.date.today().isoformat()} by the Luxury Vehicle Residual Value app.",
    "",
    "## Car",
    *[f"- {ui.NAMES[k]}: {v}" for k, v in car.items()],
    "",
    "## Estimate",
    f"- Estimated asking price: {ui.inr(pr.predicted_price)}",
    f"- 80% range: {ui.inr(pr.range_low)} to {ui.inr(pr.range_high)}",
    f"- Listings of this model in the data: {r['listings']}",
    "",
    "## What moved the estimate (SHAP, % vs the average training car)",
    *[f"- {ui.NAMES[k]}: {v:+.1f}%" for k, v in contrib.sort_values(key=abs, ascending=False).items()],
    "",
    f"## If kept ({kpy:,} km a year)",
    *[f"- In {int(p.years_from_now)} yr: {ui.inr(p.predicted_price)} ({p.change_vs_now_pct:+.0f}%)"
      for p in proj.itertuples() if p.years_from_now > 0],
    "",
    "## Caveats",
    f"- {ui.DATA_CAVEAT}",
    f"- {coverage_caveat()}",
    "- SHAP shows how the model uses inputs, not cause and effect.",
    "- 'If kept' values compare older listings at one point in time; they are not a forecast.",
])
caveats = [ui.DATA_CAVEAT, coverage_caveat(), "SHAP shows how the model uses inputs, not cause and effect.",
           "'If you keep it' values compare older listings at one point in time; they are not a forecast."]
pdf = valuation_pdf(
    car, choice, pr.predicted_price, pr.range_low, pr.range_high, r["listings"],
    [(ui.NAMES[k], v) for k, v in contrib.sort_values(key=abs, ascending=False).items()],
    [(int(p.years_from_now), int(p.vehicle_age), p.predicted_price, p.change_vs_now_pct) for p in proj.itertuples()],
    kpy, caveats)
d1, d2 = st.columns(2)
d1.download_button("Download valuation report (PDF)", pdf, file_name="valuation_report.pdf",
                   mime="application/pdf", type="primary", key="vmc_pdf")
d2.download_button("Download as Markdown", report, file_name="valuation_report.md", mime="text/markdown",
                   key="vmc_md")
