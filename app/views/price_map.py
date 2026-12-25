import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app import ui
from vrv import theme as T
from vrv.predict import price_grid

LEDE = ('How the estimated asking price of one model changes with age and kilometres together. Each cell is '
        "the model's typical specification sold by a dealer; darker means a higher price.")


def render() -> None:
    cat = ui.catalogue()
    labels = {ui.model_label(r): r for r in cat.to_dict("records")}
    names = list(labels)
    c1, c2, c3 = st.columns([1.4, 1, 1], gap="medium")
    choice = c1.selectbox("Model", names, index=names.index("BMW 5 Series") if "BMW 5 Series" in names else 0, key="pm_model")
    r = labels[choice]
    mark = c2.toggle("Mark a car on the map", value=True, key="pm_mark")
    age_lo, age_hi = int(r["min_age"]), int(r["max_age"])
    if mark:
        m_age = c2.slider("Its age (years)", age_lo, age_hi, min(max(5, age_lo), age_hi), key=f"pm_age_{choice}")
        m_km = c3.number_input("Its kilometres", 0, 160_000, int(round(r["median_km_per_year"] * max(m_age, 1), -3)),
                               step=5000, key=f"pm_km_{choice}")


    @st.cache_data(show_spinner=False)
    def grid(brand: str, model: str):
        return price_grid(brand, model, art=ui.artifact())


    g = grid(r["brand"], r["model"])
    ages = np.sort(g.vehicle_age.unique())
    kms = np.sort(g.km_driven.unique())
    z = g.pivot(index="km_driven", columns="vehicle_age", values="predicted_price").loc[kms, ages] / 1e5
    text = [[ui.inr(v * 1e5) for v in row] for row in z.values]

    fig = go.Figure(go.Heatmap(
        x=ages, y=kms / 1000, z=z.values, customdata=text, xgap=2, ygap=2,
        colorscale=[[0, "#F7F1E4"], [0.5, "#C9A65E"], [1, "#5E4512"]],
        colorbar=dict(title=dict(text="₹ lakh", side="top"), thickness=12, outlinewidth=0),
        hovertemplate="Age %{x} yrs, %{y:,.0f}k km<br>Estimate %{customdata}<extra></extra>"))
    if mark:
        fig.add_trace(go.Scatter(
            x=[m_age], y=[m_km / 1000], mode="markers", showlegend=False,
            marker=dict(symbol="circle-open", size=22, color=T.TEXT, line=dict(color=T.TEXT, width=3)),
            hovertemplate=f"Your car: age {m_age}, {m_km:,} km<extra></extra>"))
    fig.update_xaxes(title="Age (years)", dtick=1)
    fig.update_yaxes(title="Kilometres driven (thousand)", dtick=20)
    T.style(fig, f"{choice}: estimated asking price by age and kilometres ({r['listings']} listings of this model)", 520)
    ui.plot(fig)
    ui.note(f"Ages {age_lo}–{age_hi} cover most {choice} listings (5th to 95th percentile). Very low or very high "
            "kilometres for an age are rare in the data, so corners of the map are extrapolations. The circle marks the "
            "car you entered.")

    # What age and kilometres are each worth, at the marked car (or the model's middle age).
    st.subheader("What a year and 10,000 km are worth")
    base_age = m_age if mark else int(np.median(ages))
    base_km = int(kms[np.abs(kms - (m_km if mark else r["median_km_per_year"] * base_age)).argmin()])


    def at(a, k):
        k = int(kms[np.abs(kms - k).argmin()])
        return float(g.loc[(g.vehicle_age == a) & (g.km_driven == k), "predicted_price"].iloc[0])


    here = at(base_age, base_km)
    older = at(min(base_age + 1, ages.max()), base_km) if base_age < ages.max() else None
    more_km = at(base_age, base_km + 10_000) if base_km + 10_000 <= kms.max() else None
    k = st.columns(3)
    ui.stat(k[0], ui.inr(here), f"estimate at {base_age} yrs and {base_km:,} km")
    ui.stat(k[1], ui.inr(here - older) if older else "Beyond data",
            f"less for one more year of age ({100 * (older / here - 1):+.1f}%)" if older else "oldest age in the data")
    ui.stat(k[2], ui.inr(here - more_km) if more_km else "Beyond map",
            f"less for 10,000 more km ({100 * (more_km / here - 1):+.1f}%)" if more_km else "highest km on the map")

    row = g[g.vehicle_age == base_age].sort_values("km_driven")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=list(row.km_driven / 1000) + list(row.km_driven[::-1] / 1000),
                              y=list(row.range_high / 1e5) + list(row.range_low[::-1] / 1e5), mode="lines", fill="toself",
                              fillcolor=T.ACCENT_FILL, line=dict(width=0), hoverinfo="skip", name="80% range"))
    fig2.add_trace(go.Scatter(x=row.km_driven / 1000, y=row.predicted_price / 1e5, mode="lines", name="Estimate",
                              line=dict(color=T.ACCENT, width=3),
                              customdata=[ui.inr(p) for p in row.predicted_price],
                              hovertemplate="%{x:,.0f}k km: %{customdata}<extra></extra>"))
    fig2.update_xaxes(title=f"Kilometres driven (thousand), at age {base_age}")
    fig2.update_yaxes(title="Estimated asking price (₹ lakh)")
    T.style(fig2, height=320)
    ui.plot(fig2)
    ui.note("The model works on the logarithm of kilometres, so the first kilometres cost more than later ones. "
            "Like every curve in this app, this compares different cars listed at one time; it is not a forecast for "
            "one car.")
