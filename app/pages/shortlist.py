import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import ui
from vrv import theme as T

ui.setup("Shortlist",
         "Cars you saved from Value my car and Check a listing, side by side. The list lasts for this browser "
         "session only; download it to keep it.")

saved = ui.shortlist()
if not saved:
    st.info("Your shortlist is empty. Open Value My Car or Check a Listing in the sidebar, then press "
            "Add to shortlist.")
    st.stop()


def verdict(e: dict) -> str:
    if e["asking"] is None:
        return ""
    return "above range" if e["asking"] > e["high"] else "below range" if e["asking"] < e["low"] else "within range"


rows = []
for i, e in enumerate(saved):
    c = e["car"]
    rows.append({
        "#": i + 1, "Car": f"{c['vehicle_age']}-yr {c['brand']} {c['model']}", "Km": c["km_driven"],
        "Fuel / gearbox": f"{c['fuel_type']} / {c['transmission_type']}", "Seller": c["seller_type"],
        "Estimate": ui.inr(e["estimate"]), "80% range": f"{ui.inr(e['low'])} to {ui.inr(e['high'])}",
        "Asking": ui.inr(e["asking"]) if e["asking"] else "",
        "Asking vs estimate": f"{100 * (e['asking'] / e['estimate'] - 1):+.0f}%" if e["asking"] else "",
        "Verdict": verdict(e),
    })
table = pd.DataFrame(rows)

k = st.columns(3)
ui.stat(k[0], f"{len(saved)}", "cars saved")
priced = [e for e in saved if e["asking"]]
ui.stat(k[1], f"{len(priced)}", "with an asking price")
above = sum(verdict(e) == "above range" for e in priced)
ui.stat(k[2], f"{above}" if priced else "None yet",
        "asking more than their 80% range" if priced else "add an asking price in Check a listing")

# Estimates with ranges, and asking prices where given, on one shared scale.
labels = [f"#{r['#']} {r['Car']}" for r in rows][::-1]
ests = [e for e in saved][::-1]
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=[e["estimate"] / 1e5 for e in ests], y=labels, mode="markers", name="Estimate",
    marker=dict(color=T.ACCENT, size=12, line=dict(color=T.SURFACE, width=2)),
    error_x=dict(type="data", symmetric=False, array=[(e["high"] - e["estimate"]) / 1e5 for e in ests],
                 arrayminus=[(e["estimate"] - e["low"]) / 1e5 for e in ests], color=T.CONTEXT, thickness=2, width=0),
    customdata=[[ui.inr(e["estimate"]), ui.inr(e["low"]), ui.inr(e["high"])] for e in ests],
    hovertemplate="%{y}<br>Estimate %{customdata[0]}<br>80% range %{customdata[1]} to %{customdata[2]}<extra></extra>"))
asked = [(lab, e) for lab, e in zip(labels, ests, strict=True) if e["asking"]]
if asked:
    fig.add_trace(go.Scatter(
        x=[e["asking"] / 1e5 for _, e in asked], y=[lab for lab, _ in asked], mode="markers", name="Asking price",
        marker=dict(symbol="line-ns", size=20, line=dict(color=T.TEXT, width=3)),
        customdata=[ui.inr(e["asking"]) for _, e in asked],
        hovertemplate="%{y}<br>Asking %{customdata}<extra></extra>"))
fig.update_xaxes(title="₹ lakh", rangemode="tozero")
T.style(fig, height=120 + 60 * len(saved))
ui.plot(fig)
ui.note("Gold dot: estimate. Grey bar: 80% range. Black tick: the asking price you entered, if any.")

st.dataframe(table, hide_index=True, use_container_width=True,
             column_config={"Km": st.column_config.NumberColumn(format="%d")})

c1, c2, c3 = st.columns([1.4, 1, 1])
with c1:
    remove = st.selectbox("Remove a car", ["Choose a car"] + [f"#{r['#']} {r['Car']}" for r in rows], key="sl_remove")
with c2:
    st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
    if st.button("Remove", disabled=remove == "Choose a car", key="sl_remove_btn"):
        saved.pop(int(remove.split()[0][1:]) - 1)
        st.rerun()
with c3:
    st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
    if st.button("Clear shortlist", key="sl_clear"):
        saved.clear()
        st.rerun()

export = pd.DataFrame([{**e["car"], "estimate_inr": round(e["estimate"]), "range_low_inr": round(e["low"]),
                        "range_high_inr": round(e["high"]), "asking_inr": e["asking"], "verdict": verdict(e)}
                       for e in saved])
st.download_button("Download shortlist (CSV)", export.to_csv(index=False), file_name="shortlist.csv",
                   mime="text/csv")
ui.note("Estimates are for the details you entered; the model cannot see condition, trim, "
        "colour, city or service history.")
