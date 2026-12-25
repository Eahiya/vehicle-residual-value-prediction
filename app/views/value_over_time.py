import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import ui
from vrv import theme as T
from vrv.predict import value_curve

LEDE = ('Estimated value by age, not a forecast. The curves compare different cars of different ages listed '
        'at one time, so they show how asking prices differ by age, not how one car will lose value.')


def render() -> None:
    cat = ui.catalogue()
    labels = {ui.model_label(r): r for r in cat.to_dict("records")}
    defaults = [m for m in ["BMW 5 Series", "Mercedes-Benz E-Class", "Audi A6"] if m in labels]
    c1, c2 = st.columns([2, 1], gap="large")
    chosen = c1.multiselect("Compare up to 3 models", list(labels), default=defaults, max_selections=3, key="vot_models")
    kpy = c2.slider("Kilometres per year", 2000, 30000, 7500, step=500, key="vot_kpy",
                    help="Luxury listings in the data have a median of about 7,300 km per year of age.")

    show_actual = st.toggle("Show actual listings behind each curve", value=False, key="vot_actual",
                            help="Each dot is one historical listing at its own kilometres, so dots will not sit "
                                 "exactly on a curve drawn for one km-per-year setting.")
    if not chosen:
        st.info("Pick at least one model to draw its curve.")
        return

    # One accent; other lines are neutral and distinguished by dash pattern + direct labels.
    styles = [dict(color=T.ACCENT, width=3, dash="solid"), dict(color=T.SERIES2, width=2, dash="solid"),
              dict(color=T.CONTEXT, width=2, dash="dash")]
    fig = go.Figure()
    rows = []
    for name, sty in zip(chosen, styles, strict=False):
        r = labels[name]
        curve = value_curve(r["brand"], r["model"], kpy, art=ui.artifact())
        fig.add_trace(go.Scatter(
            x=curve.vehicle_age, y=curve.predicted_price / 1e5, mode="lines+markers", name=name,
            line=sty, marker=dict(size=7),
            customdata=[[ui.inr(p), ui.inr(lo), ui.inr(hi), f"{k:,.0f}"] for p, lo, hi, k in
                        zip(curve.predicted_price, curve.range_low, curve.range_high, curve.km_driven, strict=False)],
            hovertemplate=(f"{name}<br>Age %{{x}} yrs, %{{customdata[3]}} km<br>%{{customdata[0]}}"
                           "<br>80% range %{customdata[1]} to %{customdata[2]}<extra></extra>")))
        if show_actual:
            obs = ui.oof()
            obs = obs[(obs.brand == r["brand"]) & (obs.model == r["model"])]
            fig.add_trace(go.Scatter(
                x=obs.vehicle_age, y=obs.selling_price / 1e5, mode="markers", name=f"{name} listings",
                marker=dict(size=7, color=sty["color"], opacity=0.35, line=dict(width=0)), showlegend=False,
                customdata=[[ui.inr(p), f"{k:,.0f}"] for p, k in zip(obs.selling_price, obs.km_driven, strict=False)],
                hovertemplate=f"{name} listing<br>Age %{{x}} yrs, %{{customdata[1]}} km<br>Asking %{{customdata[0]}}"
                              "<extra></extra>"))
        last = curve.iloc[-1]
        first = curve.iloc[0]
        yrs = int(last.vehicle_age - first.vehicle_age)
        annual = 100 * ((last.predicted_price / first.predicted_price) ** (1 / yrs) - 1) if yrs else float("nan")
        rows.append({"Model": name, "Listings": r["listings"],
                     "Ages shown": f"{int(first.vehicle_age)}–{int(last.vehicle_age)}",
                     "Youngest shown": ui.inr(first.predicted_price),
                     "Oldest shown": ui.inr(last.predicted_price),
                     "Average change per year": f"{annual:.1f}%"})
    ages = [a for tr in fig.data for a in tr.x]
    fig.update_xaxes(title="Age (years)", dtick=1, range=[min(ages) - 0.6, max(ages) + 0.6] if ages else None)
    fig.update_yaxes(title="Estimated asking price (₹ lakh)", rangemode="tozero")
    T.style(fig, height=480)
    fig.update_layout(showlegend=len(chosen) > 1 or show_actual)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    ui.note("Each curve uses the model's typical specification, a dealer seller, and the chosen kilometres per "
            "year. Ages are limited to the span where most of that model's listings sit (5th to 95th percentile). "
            "Hover a point for its 80% range.")
    art = ui.artifact()
    if art["model_name"] == "ridge":
        ui.note("The model in use (Ridge regression, chosen because tuned XGBoost was not clearly more accurate) "
                "applies the same percentage change per year of age to every car, so curves differ in level and in "
                "the ages shown, not in shape. Brand-level differences in value retention are estimated separately "
                "on the Method and Limits page.")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
