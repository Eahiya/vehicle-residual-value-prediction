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
</style>
"""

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


def range_bar(low: float, mid: float, high: float) -> None:
    """Price range drawn on a scale padded 25% either side of the interval."""
    span = high - low
    lo_s, hi_s = low - 0.25 * span, high + 0.25 * span

    def pos(v):
        return 100 * (v - lo_s) / (hi_s - lo_s)

    html = f"""
    <div class="vr-range" role="img" aria-label="80% range {inr(low)} to {inr(high)}, estimate {inr(mid)}">
      <div class="vr-track"></div>
      <div class="vr-band" style="left:{pos(low):.1f}%; width:{pos(high) - pos(low):.1f}%"></div>
      <div class="vr-mark" style="left:calc({pos(mid):.1f}% - 1px)"></div>
      <div class="vr-lab" style="left:{pos(low):.1f}%">{inr(low)}</div>
      <div class="vr-lab" style="left:{pos(high):.1f}%">{inr(high)}</div>
    </div>"""
    st.markdown(html, unsafe_allow_html=True)
