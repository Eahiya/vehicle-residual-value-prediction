import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import ui
from app.views import deal_finder
from vrv import config as C
from vrv import theme as T

ui.setup("Market explorer",
         f"All {len(ui.oof()):,} cleaned luxury listings in the dataset.")

df = ui.oof().copy()
df["car"] = df.brand + " " + df.model
f1, f2, f3, f4 = st.columns([1.6, 1.2, 1, 1], gap="medium")
brands = f1.multiselect("Brands", sorted(df.brand.unique()), placeholder="All brands")
age_lo, age_hi = f2.slider("Age (years)", 0, int(df.vehicle_age.max()), (0, int(df.vehicle_age.max())))
fuel = f3.selectbox("Fuel", ["All", *sorted(df.fuel_type.unique())])
seller = f4.selectbox("Seller", ["All", *sorted(df.seller_type.unique())])
v = df[df.vehicle_age.between(age_lo, age_hi)]
if brands:
    v = v[v.brand.isin(brands)]
if fuel != "All":
    v = v[v.fuel_type == fuel]
if seller != "All":
    v = v[v.seller_type == seller]
if v.empty:
    st.info("No listings match these filters. Widen the age span or clear a filter.")
    st.stop()

k = st.columns(4)
ui.stat(k[0], f"{len(v):,}", "listings")
ui.stat(k[1], ui.inr(v.selling_price.median()), "median asking price")
ui.stat(k[2], f"{v.vehicle_age.median():.0f} yrs", "median age")
ui.stat(k[3], f"{v.km_driven.median():,.0f}", "median km")
if len(v) < C.MIN_LISTINGS:
    st.warning(f"Only {len(v)} listings match; summaries from fewer than {C.MIN_LISTINGS} listings are fragile.")

tab1, tab_deals, tab2, tab3, tab4 = st.tabs(["Price and age", "Deal finder", "Models", "Brand value retention",
                                             "Business questions (SQL)"])

with tab_deals:
    ui.lede(deal_finder.LEDE)
    deal_finder.render(v)

with tab1:
    fig = go.Figure(go.Scatter(
        x=v.vehicle_age + (v.index % 7 - 3) * 0.04, y=v.selling_price / 1e5, mode="markers",
        marker=dict(color=T.ACCENT, size=7, opacity=0.45, line=dict(width=0)),
        customdata=[[c, ui.inr(p), f"{km:,}"] for c, p, km in zip(v.car, v.selling_price, v.km_driven,
                                                                    strict=False)],
        hovertemplate="%{customdata[0]}<br>%{customdata[1]}, %{customdata[2]} km<extra></extra>"))
    med = v.groupby("vehicle_age").selling_price.agg(["median", "size"]).reset_index()
    med = med[med["size"] >= 5]
    fig.add_trace(go.Scatter(x=med.vehicle_age, y=med["median"] / 1e5, mode="lines+markers",
                             line=dict(color=T.TEXT, width=2), marker=dict(size=6), name="Median",
                             customdata=med["size"], hovertemplate="Age %{x}: median ₹%{y:.1f} lakh "
                                                                   "(n=%{customdata})<extra></extra>"))
    fig.update_yaxes(type="log", title="Asking price (₹ lakh, log scale)", **ui.LAKH_TICKS)
    fig.update_xaxes(title="Age (years)", dtick=1, range=[v.vehicle_age.min() - 0.6, v.vehicle_age.max() + 0.6])
    T.style(fig, f"{len(v):,} listings; the line is the median at each age with at least 5 listings", 460)
    fig.update_layout(showlegend=False)
    ui.plot(fig)
    hist = v.vehicle_age.value_counts().sort_index()
    fig = go.Figure(go.Bar(x=hist.index, y=hist.values, marker=dict(color=T.CONTEXT, cornerradius=3),
                           hovertemplate="Age %{x}: %{y} listings<extra></extra>"))
    fig.update_xaxes(title="Age (years)", dtick=1, range=[v.vehicle_age.min() - 0.6, v.vehicle_age.max() + 0.6])
    fig.update_yaxes(title="Listings")
    T.style(fig, "How old the listed cars are", 280)
    ui.plot(fig)

with tab2:
    counts = v.car.value_counts()
    keep = counts[counts >= C.MIN_LISTINGS].index
    hidden = int((counts < C.MIN_LISTINGS).sum())
    if len(keep) == 0:
        st.info(f"No model has {C.MIN_LISTINGS} or more listings under these filters.")
    else:
        order = v[v.car.isin(keep)].groupby("car").selling_price.median().sort_values().index
        fig = go.Figure()
        for c in order:
            s = v[v.car == c]
            fig.add_trace(go.Box(x=s.selling_price / 1e5, name=f"{c} ({len(s)})", marker_color=T.ACCENT,
                                 line=dict(color=T.ACCENT, width=1.5), fillcolor=T.ACCENT_FILL,
                                 boxpoints=False, hoverinfo="x+name"))
        fig.update_xaxes(type="log", title="Asking price (₹ lakh, log scale)", **ui.LAKH_TICKS)
        T.style(fig, "Asking price spread by model (box = middle half of listings)", 120 + 34 * len(order))
        fig.update_layout(showlegend=False)
        ui.plot(fig)
    ui.note(f"Models with fewer than {C.MIN_LISTINGS} listings under these filters are hidden ({hidden} hidden). "
            "Numbers in brackets are listing counts.")

with tab3:
    a = ui.analysis()
    dep = pd.DataFrame(a["brand_annual_change"]).iloc[::-1]
    fig = go.Figure(go.Scatter(
        x=dep.annual_change_pct, y=[f"{b} (n={n})" for b, n in zip(dep.brand, dep.listings, strict=False)],
        mode="markers", marker=dict(color=T.ACCENT, size=12, line=dict(color=T.SURFACE, width=2)),
        error_x=dict(type="data", symmetric=False, array=dep.ci_high - dep.annual_change_pct,
                     arrayminus=dep.annual_change_pct - dep.ci_low, color=T.CONTEXT, thickness=2, width=0),
        hovertemplate="%{y}<br>%{x:.1f}% per year<extra></extra>"))
    fig.update_xaxes(title="Estimated change in asking price per extra year of age", ticksuffix="%")
    T.style(fig, a["chart_titles"]["01"], 440)
    ui.plot(fig)
    ui.note("From a regression on all listings that controls for model, kilometres, fuel, gearbox and seller "
            f"(brands with at least {C.MIN_LISTINGS} listings; 95% bootstrap intervals). Overlapping intervals "
            "mean the data cannot tell those brands apart. Not affected by the filters above.")
    km = pd.DataFrame(a["km_band_effects"])
    st.markdown("**Kilometres per year, same model and age**")
    st.dataframe(km.assign(**{"Effect": km.effect_pct.map(lambda x: f"{x:+.1f}%"),
                              "95% CI": [f"{lo:+.1f}% to {hi:+.1f}%" for lo, hi in
                                         zip(km.ci_low, km.ci_high, strict=False)]})
                 [["band", "n", "Effect", "95% CI"]].rename(columns={"band": "Km per year", "n": "Listings"}),
                 hide_index=True, width="stretch")

with tab4:
    ui.note("Eight business questions answered with DuckDB SQL over the cleaned data (sql/*.sql). They use all "
            "listings and ignore the filters above.")
    for f in sorted((C.ROOT / "sql").glob("*.sql")):
        question = f.read_text().splitlines()[0].lstrip("- ").strip()
        res = C.REPORTS / "sql" / f"{f.stem}.csv"
        if not res.exists():
            continue
        with st.expander(question):
            st.dataframe(pd.read_csv(res), hide_index=True, width="stretch")
            st.code(f.read_text(), language="sql")
