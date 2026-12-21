"""Shared Streamlit helpers: styling, cached loaders, formatting."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from vrv import config as C  # noqa: E402
from vrv import theme as T  # noqa: E402
from vrv.formatting import inr  # noqa: E402,F401
from vrv.predict import load_artifact, load_metrics  # noqa: E402,F401

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, button, input, select, textarea {{
  font-family: 'Manrope', -apple-system, 'Segoe UI', Roboto, sans-serif;
  font-feature-settings: 'tnum' 1;
}}
.block-container {{ max-width: 1080px; padding-top: 2.2rem; }}
h1 {{ font-weight: 800; letter-spacing: -0.02em; font-size: 2.1rem; }}
h2, h3 {{ font-weight: 700; letter-spacing: -0.01em; }}
p, li {{ max-width: 72ch; }}
.vr-note {{ color: {T.MUTED}; font-size: 0.92rem; line-height: 1.5; }}
.vr-banner {{ border-left: 3px solid {T.ACCENT}; background: {T.PANEL}; padding: 0.75rem 1rem;
  border-radius: 0 6px 6px 0; color: {T.TEXT}; font-size: 0.93rem; margin: 0.4rem 0 1.2rem; }}
.vr-price {{ font-size: clamp(2.6rem, 8vw, 4.4rem); font-weight: 800; letter-spacing: -0.035em;
  line-height: 1; color: {T.TEXT}; margin: 0.2rem 0 0.4rem; }}
.vr-sub {{ color: {T.MUTED}; font-size: 1rem; }}
.vr-range {{ position: relative; height: 54px; margin: 1.4rem 0 0.6rem; }}
.vr-track {{ position: absolute; top: 20px; left: 0; right: 0; height: 2px; background: {T.GRID}; }}
.vr-band {{ position: absolute; top: 14px; height: 14px; background: {T.ACCENT}; opacity: 0.28; border-radius: 4px; }}
.vr-mark {{ position: absolute; top: 8px; width: 3px; height: 26px; background: {T.ACCENT}; border-radius: 2px; }}
.vr-lab {{ position: absolute; top: 36px; font-size: 0.85rem; color: {T.MUTED}; transform: translateX(-50%);
  white-space: nowrap; }}
.vr-stat b {{ display: block; font-size: 1.35rem; font-weight: 700; color: {T.TEXT}; }}
.vr-stat span {{ color: {T.MUTED}; font-size: 0.88rem; }}
[data-testid="stSidebarNav"] a span {{ font-weight: 600; }}
[data-testid="stPageLink"] p {{ font-weight: 700; font-size: 1.05rem; color: {T.ACCENT}; }}
.vr-verdict {{ font-size: clamp(1.7rem, 4.5vw, 2.6rem); font-weight: 800; letter-spacing: -0.02em;
  line-height: 1.1; color: {T.TEXT}; margin: 0.2rem 0 0.8rem; }}
.vr-ask {{ position: absolute; top: 2px; width: 3px; height: 38px; background: {T.TEXT}; border-radius: 2px; }}
.vr-asklab {{ position: absolute; top: -20px; font-size: 0.85rem; color: {T.TEXT}; font-weight: 700;
  transform: translateX(-50%); white-space: nowrap; }}
</style>
"""

_TICKS = [3, 5, 10, 20, 30, 50, 100, 200, 400]
LAKH_TICKS = {"tickvals": _TICKS, "ticktext": [str(t) for t in _TICKS]}  # readable ticks on log-scale lakh axes

DATA_CAVEAT = ("These are historical online asking prices from CarDekho listings, not confirmed sale prices. "
               "The data file has no collection date, so prices may be out of date.")


def setup(title: str) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)


def banner(text: str) -> None:
    st.markdown(f'<div class="vr-banner">{text}</div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<p class="vr-note">{text}</p>', unsafe_allow_html=True)


@st.cache_resource
def artifact() -> dict:
    return load_artifact()


@st.cache_data
def metrics() -> dict:
    return load_metrics()


@st.cache_data
def analysis() -> dict:
    return json.loads((C.REPORTS / "analysis.json").read_text())


@st.cache_data
def oof() -> pd.DataFrame:
    return pd.read_csv(C.OOF_CSV)


def catalogue() -> pd.DataFrame:
    return pd.DataFrame(artifact()["catalogue"])


def model_label(r) -> str:
    return f"{r['brand']} {r['model']}"


def range_bar(low: float, mid: float, high: float, asking: float | None = None) -> None:
    """Price range drawn on a scale padded 25% either side of the interval (and the asking price, if given)."""
    span = high - low
    lo_s, hi_s = low - 0.25 * span, high + 0.25 * span
    if asking is not None:
        lo_s, hi_s = min(lo_s, asking - 0.1 * span), max(hi_s, asking + 0.1 * span)

    def pos(v):
        return 100 * (v - lo_s) / (hi_s - lo_s)

    html = f"""
    <div class="vr-range" style="margin-top:{'2.2rem' if asking is not None else '1.4rem'}" role="img"
      aria-label="80% range {inr(low)} to {inr(high)}, estimate {inr(mid)}">
      <div class="vr-track"></div>
      <div class="vr-band" style="left:{pos(low):.1f}%; width:{pos(high) - pos(low):.1f}%"></div>
      <div class="vr-mark" style="left:calc({pos(mid):.1f}% - 1px)"></div>
      <div class="vr-lab" style="left:{pos(low):.1f}%">{inr(low)}</div>
      <div class="vr-lab" style="left:{pos(high):.1f}%">{inr(high)}</div>
      {"" if asking is None else f'<div class="vr-ask" style="left:calc({pos(asking):.1f}% - 1px)"></div>'
       f'<div class="vr-asklab" style="left:{pos(asking):.1f}%; transform:translateX('
       f'{"-100%" if pos(asking) > 80 else "0" if pos(asking) < 20 else "-50%"})">Asking {inr(asking)}</div>'}
    </div>"""
    st.markdown(html, unsafe_allow_html=True)


NAMES = {"vehicle_age": "Age", "km_driven": "Kilometres", "model": "Model", "brand": "Brand",
         "engine": "Engine size", "max_power": "Power", "mileage": "Fuel efficiency", "seats": "Seats",
         "fuel_type": "Fuel", "transmission_type": "Gearbox", "seller_type": "Seller"}


def car_form(key: str, default_model: str = "BMW 5 Series", default_age: int = 5,
             compact: bool = False) -> tuple[dict, dict, list[str]]:
    """Inputs for one car. Returns (car dict, catalogue row, warnings). `key` keeps widgets unique."""
    cat = catalogue()
    labels = {model_label(r): r for r in cat.to_dict("records")}
    names = list(labels)
    choice = st.selectbox("Model", names, index=names.index(default_model) if default_model in names else 0,
                          key=f"{key}_model", help="Only models with at least 20 listings in the data are offered.")
    r = labels[choice]
    age = st.slider("Age (years)", 0, 20, min(max(default_age, r["min_age"]), r["max_age"]), key=f"{key}_age")
    km = st.number_input("Kilometres driven", min_value=0, max_value=500_000, step=1000, key=f"{key}_km_{choice}",
                         value=int(round(r["median_km_per_year"] * max(age, 1), -3)))
    if compact:
        fuel = st.selectbox("Fuel", r["fuel_types"], index=r["fuel_types"].index(r["fuel_type"]),
                            key=f"{key}_fuel_{choice}")
        gear = st.selectbox("Gearbox", r["transmission_types"],
                            index=r["transmission_types"].index(r["transmission_type"]), key=f"{key}_gear_{choice}")
    else:
        c1, c2 = st.columns(2)
        fuel = c1.selectbox("Fuel", r["fuel_types"], index=r["fuel_types"].index(r["fuel_type"]),
                            key=f"{key}_fuel_{choice}")
        gear = c2.selectbox("Gearbox", r["transmission_types"],
                            index=r["transmission_types"].index(r["transmission_type"]), key=f"{key}_gear_{choice}")
    seller = st.radio("Seller", ["Dealer", "Individual", "Trustmark Dealer"], horizontal=True, key=f"{key}_seller")
    with st.expander("Engine and specification (pre-filled with this model's typical values)"):
        engine = st.number_input("Engine (cc)", 600, 8000, int(r["engine"]), step=50, key=f"{key}_eng_{choice}")
        power = st.number_input("Maximum power (bhp)", 30.0, 1000.0, float(r["max_power"]), step=5.0,
                                key=f"{key}_pow_{choice}")
        mileage = st.number_input("Fuel efficiency (km per litre)", 2.0, 40.0, float(r["mileage"]), step=0.5,
                                  key=f"{key}_mil_{choice}")
        seats = st.number_input("Seats", 2, 10, int(r["seats"]), key=f"{key}_seats_{choice}")
    warnings = []
    if not (r["min_age"] <= age <= r["max_age"]):
        warnings.append(f"Most {choice} listings are {r['min_age']}–{r['max_age']} years old. "
                        "Outside that span the estimate is an extrapolation.")
    if km / max(age, 1) > 100_000:
        warnings.append("ERROR: more than 100,000 km per year, which the cleaning rules treat as impossible.")
    car = dict(brand=r["brand"], model=r["model"], vehicle_age=age, km_driven=int(km), seller_type=seller,
               fuel_type=fuel, transmission_type=gear, mileage=float(mileage), engine=int(engine),
               max_power=float(power), seats=int(seats))
    return car, r, warnings


def shap_chart(sv, height: int = 330):
    """Horizontal bars of SHAP contributions as % effects on the estimate."""
    import numpy as np
    import plotly.graph_objects as go

    contrib = sv.drop("base_value")
    pct = (np.exp(contrib) - 1) * 100
    order = contrib.abs().sort_values().index[-8:]
    fig = go.Figure(go.Bar(
        x=pct[order], y=[NAMES[k] for k in order], orientation="h",
        marker=dict(color=[T.ACCENT if v >= 0 else T.CONTEXT for v in pct[order]], cornerradius=4),
        hovertemplate="%{y}: %{x:+.1f}%<extra></extra>", text=[f"{v:+.0f}%" for v in pct[order]],
        textposition="outside", textfont=dict(color=T.TEXT), cliponaxis=False))
    fig.add_vline(x=0, line=dict(color=T.MUTED, width=1))
    lo, hi = float(min(pct[order].min(), 0)), float(max(pct[order].max(), 0))
    pad = 0.22 * (hi - lo or 1)
    fig.update_xaxes(ticksuffix="%", title="Effect on this estimate", range=[lo - pad, hi + pad])
    T.style(fig, height=height)
    fig.update_layout(margin=dict(l=10, r=40, t=10, b=40))
    return fig


def stat(col, value: str, label: str) -> None:
    col.markdown(f'<div class="vr-stat"><b>{value}</b><span>{label}</span></div>', unsafe_allow_html=True)


def plot(fig) -> None:
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def calibration_size() -> int:
    from vrv.predict import calibration_residuals

    return int(len(calibration_residuals()))
