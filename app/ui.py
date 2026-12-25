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
:root {{ --vr-accent: {T.ACCENT}; --vr-muted: {T.MUTED}; --vr-line: {T.LINE}; --vr-panel: {T.PANEL}; }}
html, body, .stApp {{ font-feature-settings: 'tnum' 1, 'lnum' 1; }}
.block-container {{ max-width: 1120px; padding-top: 2.6rem; padding-bottom: 4rem; }}
h1, h2, h3 {{ font-family: 'Barlow Semi Condensed', Rupee, sans-serif !important; }}
h1 {{ font-weight: 700 !important; font-size: clamp(2.1rem, 4.4vw, 2.9rem) !important; line-height: 1.02 !important;
  letter-spacing: -0.01em; padding-bottom: 0.35rem !important; }}
h2 {{ font-weight: 600 !important; font-size: 1.6rem !important; letter-spacing: 0; }}
h3 {{ font-weight: 600 !important; font-size: 1.25rem !important; }}
p, li {{ max-width: 74ch; }}
/* page header: purpose line, then a slim data note */
.vr-lede {{ font-size: 1.12rem; line-height: 1.5; color: {T.TEXT}; max-width: 80ch; margin: 0 0 0.9rem; }}
.vr-data {{ display: flex; gap: 0.6rem; align-items: baseline; color: {T.MUTED}; font-size: 0.88rem;
  line-height: 1.45; max-width: 92ch; margin: 0 0 1.9rem; padding: 0.15rem 0 0.15rem 0.75rem;
  border-left: 2px solid {T.ACCENT}; }}
.vr-note {{ color: {T.MUTED}; font-size: 0.92rem; line-height: 1.5; }}
.vr-banner {{ border-left: 2px solid {T.ACCENT}; padding: 0.15rem 0 0.15rem 0.75rem; color: {T.MUTED};
  font-size: 0.92rem; line-height: 1.5; margin: 0.4rem 0 1.4rem; }}
/* price readout: the one loud element, set like an instrument display */
.vr-kicker {{ color: {T.MUTED}; font-size: 0.98rem; margin-bottom: 0.1rem; }}
.vr-price {{ font-family: 'Barlow Semi Condensed', Rupee, sans-serif; font-size: clamp(3rem, 8vw, 5rem);
  font-weight: 700; letter-spacing: -0.015em; line-height: 0.95; color: {T.TEXT}; margin: 0.15rem 0 0.5rem; }}
.vr-sub {{ color: {T.MUTED}; font-size: 1rem; }}
.vr-range {{ position: relative; height: 54px; margin: 1.4rem 0 0.6rem; }}
.vr-track {{ position: absolute; top: 20px; left: 0; right: 0; height: 2px; background: var(--vr-line); }}
.vr-band {{ position: absolute; top: 13px; height: 16px; background: {T.ACCENT}; opacity: 0.3; border-radius: 3px; }}
.vr-mark {{ position: absolute; top: 6px; width: 3px; height: 30px; background: {T.ACCENT}; border-radius: 2px; }}
.vr-lab {{ position: absolute; top: 38px; font-size: 0.85rem; color: {T.MUTED}; transform: translateX(-50%);
  white-space: nowrap; }}
.vr-stat b {{ display: block; font-family: 'Barlow Semi Condensed', Rupee, sans-serif; font-size: 1.6rem;
  font-weight: 600; line-height: 1.1; color: {T.TEXT}; }}
.vr-stat span {{ color: {T.MUTED}; font-size: 0.88rem; line-height: 1.35; display: block; margin-top: 0.15rem; }}
.vr-verdict {{ font-family: 'Barlow Semi Condensed', Rupee, sans-serif; font-size: clamp(1.9rem, 4.5vw, 2.8rem);
  font-weight: 700; line-height: 1.02; color: {T.TEXT}; margin: 0.2rem 0 0.9rem; }}
.vr-ask {{ position: absolute; top: 0; width: 3px; height: 42px; background: {T.TEXT}; border-radius: 2px; }}
.vr-asklab {{ position: absolute; top: -22px; font-size: 0.85rem; color: {T.TEXT}; font-weight: 600;
  transform: translateX(-50%); white-space: nowrap; }}
/* tool rows on Home: whole row is the link */
.vr-group {{ color: {T.MUTED}; font-size: 0.95rem; margin: 2.2rem 0 0.4rem; }}
[data-testid="stPageLink"] a {{ padding: 0.7rem 0.9rem; border: 1px solid var(--vr-line);
  border-radius: 6px; background: transparent; transition: border-color .15s, background .15s; }}
[data-testid="stPageLink"] a:hover {{ border-color: {T.ACCENT}; background: var(--vr-panel); }}
[data-testid="stPageLink"] a:focus-visible {{ outline: 2px solid {T.ACCENT}; outline-offset: 2px; }}
[data-testid="stPageLink"] p {{ font-weight: 600; font-size: 1.05rem; color: {T.TEXT}; }}
.vr-tooldesc {{ color: {T.MUTED}; font-size: 0.9rem; line-height: 1.45; margin: -0.6rem 0 1.1rem 0.95rem; }}
[data-testid="stSidebarNav"] a span {{ font-weight: 500; }}
[data-testid="stSidebarNavSeparator"] {{ display: none; }}
/* multiselect chips stay neutral: brass is kept for the estimate itself */
[data-testid="stMultiSelectTagsContainer"] > span > span {{ background-color: #ECEEF1 !important; color: {T.TEXT} !important; }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; }} }}
</style>
"""

_TICKS = [3, 5, 10, 20, 30, 50, 100, 200, 400]
LAKH_TICKS = {"tickvals": _TICKS, "ticktext": [str(t) for t in _TICKS]}  # readable ticks on log-scale lakh axes

DATA_CAVEAT = ("These are historical online asking prices from CarDekho listings, not confirmed sale prices. "
               "The data file has no collection date, so prices may be out of date.")


def setup(title: str, lede: str | None = None, caveat: bool | str = True) -> None:
    """Page header: title, one-line purpose, then a slim data note (the data caveat by default)."""
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title, anchor=False)
    if lede:
        st.markdown(f'<p class="vr-lede">{lede}</p>', unsafe_allow_html=True)
    if caveat:
        st.markdown(f'<div class="vr-data">{DATA_CAVEAT if caveat is True else caveat}</div>', unsafe_allow_html=True)


def lede(text: str) -> None:
    st.markdown(f'<p class="vr-lede">{text}</p>', unsafe_allow_html=True)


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


LINK_FIELDS = {"model": "model", "age": "vehicle_age", "km": "km_driven", "fuel": "fuel_type",
               "gear": "transmission_type", "seller": "seller_type", "engine": "engine", "power": "max_power",
               "kmpl": "mileage", "seats": "seats"}
SELLERS = ["Dealer", "Individual", "Trustmark Dealer"]


def link_value(name: str, cast, ok=lambda v: True):
    """A validated value from the page address (shareable links), or None if absent or invalid."""
    raw = st.query_params.get(name)
    if raw is None:
        return None
    try:
        v = cast(raw)
    except (TypeError, ValueError):
        return None
    return v if ok(v) else None


def share_link(car: dict, **extra) -> None:
    """Write the car's details (plus extras such as an asking price) into the page address."""
    params = {short: (f"{car['brand']} {car['model']}" if short == "model" else car[long])
              for short, long in LINK_FIELDS.items()}
    params.update(extra)
    st.query_params.from_dict({k: str(v) for k, v in params.items()})
    st.caption("The page address now holds these details: copy it from your browser to share or bookmark "
               "this valuation.")


def car_form(key: str, default_model: str = "BMW 5 Series", default_age: int = 5,
             compact: bool = False, from_link: bool = False) -> tuple[dict, dict, list[str]]:
    """Inputs for one car. Returns (car dict, catalogue row, warnings). `key` keeps widgets unique.

    With `from_link`, defaults come from the page address when it holds valid values (see share_link).
    """
    cat = catalogue()
    labels = {model_label(r): r for r in cat.to_dict("records")}
    names = list(labels)

    def link(name, cast, ok=lambda v: True):
        return link_value(name, cast, ok) if from_link else None

    default_model = link("model", str, lambda v: v in labels) or default_model
    choice = st.selectbox("Model", names, index=names.index(default_model) if default_model in names else 0,
                          key=f"{key}_model", help="Only models with at least 20 listings in the data are offered.")
    r = labels[choice]
    age_default = link("age", int, lambda v: 0 <= v <= 20)
    age = st.slider("Age (years)", 0, 20,
                    age_default if age_default is not None else min(max(default_age, r["min_age"]), r["max_age"]),
                    key=f"{key}_age")
    km_default = link("km", int, lambda v: 0 <= v <= 500_000)
    km = st.number_input("Kilometres driven", min_value=0, max_value=500_000, step=1000, key=f"{key}_km_{choice}",
                         value=km_default if km_default is not None else int(round(r["median_km_per_year"] * max(age, 1), -3)))
    fuel_default = link("fuel", str, lambda v: v in r["fuel_types"]) or r["fuel_type"]
    gear_default = link("gear", str, lambda v: v in r["transmission_types"]) or r["transmission_type"]
    seller_default = link("seller", str, lambda v: v in SELLERS) or "Dealer"
    engine_default = link("engine", lambda v: int(float(v)), lambda v: 600 <= v <= 8000) or int(r["engine"])
    power_default = link("power", float, lambda v: 30 <= v <= 1000) or float(r["max_power"])
    kmpl_default = link("kmpl", float, lambda v: 2 <= v <= 40) or float(r["mileage"])
    seats_default = link("seats", lambda v: int(float(v)), lambda v: 2 <= v <= 10) or int(r["seats"])
    if compact:
        fuel = st.selectbox("Fuel", r["fuel_types"], index=r["fuel_types"].index(fuel_default),
                            key=f"{key}_fuel_{choice}")
        gear = st.selectbox("Gearbox", r["transmission_types"],
                            index=r["transmission_types"].index(gear_default), key=f"{key}_gear_{choice}")
    else:
        c1, c2 = st.columns(2)
        fuel = c1.selectbox("Fuel", r["fuel_types"], index=r["fuel_types"].index(fuel_default),
                            key=f"{key}_fuel_{choice}")
        gear = c2.selectbox("Gearbox", r["transmission_types"],
                            index=r["transmission_types"].index(gear_default), key=f"{key}_gear_{choice}")
    seller = st.radio("Seller", SELLERS, index=SELLERS.index(seller_default), horizontal=True, key=f"{key}_seller")
    with st.expander("Engine and specification (pre-filled with this model's typical values)"):
        engine = st.number_input("Engine (cc)", 600, 8000, engine_default, step=50, key=f"{key}_eng_{choice}")
        power = st.number_input("Maximum power (bhp)", 30.0, 1000.0, power_default, step=5.0,
                                key=f"{key}_pow_{choice}")
        mileage = st.number_input("Fuel efficiency (km per litre)", 2.0, 40.0, kmpl_default, step=0.5,
                                  key=f"{key}_mil_{choice}")
        seats = st.number_input("Seats", 2, 10, seats_default, key=f"{key}_seats_{choice}")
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
    fig.update_xaxes(ticksuffix="%", title="Effect compared with an average luxury listing", range=[lo - pad, hi + pad])
    T.style(fig, height=height)
    fig.update_layout(margin=dict(l=10, r=40, t=10, b=40))
    return fig


def stat(col, value: str, label: str) -> None:
    col.markdown(f'<div class="vr-stat"><b>{value}</b><span>{label}</span></div>', unsafe_allow_html=True)


def plot(fig) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def calibration_size() -> int:
    from vrv.predict import calibration_residuals

    return int(len(calibration_residuals()))


def shortlist() -> list[dict]:
    """Cars saved in this browser session (cleared when the session ends)."""
    return st.session_state.setdefault("shortlist", [])


def shortlist_button(car: dict, estimate: float, low: float, high: float, asking: float | None = None,
                     key: str = "add") -> None:
    """Button that saves the car, its estimate and range (and an asking price, if given) to the shortlist."""
    entry = {"car": dict(car), "estimate": float(estimate), "low": float(low), "high": float(high),
             "asking": None if asking is None else float(asking)}
    saved = shortlist()
    already = any(e["car"] == entry["car"] and e["asking"] == entry["asking"] for e in saved)
    label = f"Saved to shortlist ({len(saved)})" if already else "Add to shortlist"
    if st.button(label, key=key, disabled=already, help="Kept for this browser session only."):
        saved.append(entry)
        st.toast(f"Added the {car['vehicle_age']}-year-old {car['brand']} {car['model']} to your shortlist")
        st.rerun()
