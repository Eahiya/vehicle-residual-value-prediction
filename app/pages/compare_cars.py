import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import ui
from vrv import theme as T
from vrv.predict import explain, keep_projection, predict_with_range, to_frame

ui.setup("Compare cars")
ui.banner("Value two or three specific cars side by side, for example when choosing between listings. "
          + ui.DATA_CAVEAT)

n = st.radio("Number of cars", [2, 3], horizontal=True, key="cmp_n")
defaults = [("BMW 5 Series", 5), ("Mercedes-Benz E-Class", 5), ("Audi A6", 5)]
cols = st.columns(n, gap="large")
cars, rows = [], []
for i, col in enumerate(cols):
    with col:
        st.markdown(f"**Car {i + 1}**")
        car, r, warnings = ui.car_form(f"cmp{i}", *defaults[i], compact=True)
        for w in warnings:
            (st.error if w.startswith("ERROR") else st.warning)(w.replace("ERROR: ", ""))
        cars.append(car)
        rows.append(r)

art = ui.artifact()
X = to_frame(cars)
pr = predict_with_range(X, art)
sv = explain(X, art)
labels = [f"Car {i + 1}: {c['vehicle_age']}-yr {ui.model_label(r)}" for i, (c, r) in enumerate(zip(cars, rows,
                                                                                                    strict=False))]

st.subheader("Estimates")
scols = st.columns(n)
for i, col in enumerate(scols):
    ui.stat(col, ui.inr(pr.predicted_price.iloc[i]), labels[i])
    col.caption(f"80% range {ui.inr(pr.range_low.iloc[i])} to {ui.inr(pr.range_high.iloc[i])}")

fig = go.Figure(go.Scatter(
    x=pr.predicted_price / 1e5, y=labels, mode="markers",
    marker=dict(color=T.ACCENT, size=12, line=dict(color=T.SURFACE, width=2)),
    error_x=dict(type="data", symmetric=False, array=(pr.range_high - pr.predicted_price) / 1e5,
                 arrayminus=(pr.predicted_price - pr.range_low) / 1e5, color=T.CONTEXT, thickness=2, width=0),
    hovertemplate="%{y}<br>₹%{x:.2f} lakh<extra></extra>"))
fig.update_xaxes(title="Estimated asking price with 80% range (₹ lakh)", rangemode="tozero")
fig.update_yaxes(autorange="reversed")
T.style(fig, height=110 + 70 * n)
ui.plot(fig)

st.subheader("Side by side")
table = {}
for i, (c, r) in enumerate(zip(cars, rows, strict=False)):
    proj = keep_projection(c, years=3, art=art)
    table[f"Car {i + 1}"] = {
        "Model": ui.model_label(r), "Age": f"{c['vehicle_age']} yrs", "Kilometres": f"{c['km_driven']:,}",
        "Fuel / gearbox": f"{c['fuel_type']} / {c['transmission_type']}", "Seller": c["seller_type"],
        "Estimate": ui.inr(pr.predicted_price.iloc[i]),
        "80% range": f"{ui.inr(pr.range_low.iloc[i])} to {ui.inr(pr.range_high.iloc[i])}",
        "In 3 years": f"{ui.inr(proj.predicted_price.iloc[-1])} "
                                             f"({proj.change_vs_now_pct.iloc[-1]:+.0f}%)",
        "Listings of this model": r["listings"],
    }
st.dataframe(pd.DataFrame(table), use_container_width=True)
ui.note("'In 3 years' shows what similar listings three years older ask in the same data, at each "
        "car's current kilometres per year. It is not a forecast.")

st.subheader("What drives each estimate")
contrib = (np.exp(sv.drop(columns="base_value")).T - 1) * 100
contrib.index = [ui.NAMES[k] for k in contrib.index]
contrib.columns = [f"Car {i + 1}" for i in range(n)]
order = contrib.abs().max(axis=1).sort_values(ascending=False).index[:8]
dash = ["solid", "solid", "dash"]
colors = [T.ACCENT, "#C8CCD2", T.CONTEXT]
fig2 = go.Figure()
for i, c in enumerate(contrib.columns):
    fig2.add_trace(go.Bar(y=list(order), x=contrib.loc[order, c], orientation="h", name=c,
                          marker=dict(color=colors[i], cornerradius=3,
                                      pattern=dict(shape="/" if dash[i] == "dash" else "")),
                          hovertemplate=f"{c} %{{y}}: %{{x:+.1f}}%<extra></extra>"))
fig2.add_vline(x=0, line=dict(color=T.MUTED, width=1))
fig2.update_layout(barmode="group")
fig2.update_xaxes(title="Effect on estimate vs the average training car (SHAP, %)", ticksuffix="%")
fig2.update_yaxes(autorange="reversed")
T.style(fig2, height=420)
ui.plot(fig2)
ui.note("SHAP describes how the model uses inputs, not cause and effect.")
