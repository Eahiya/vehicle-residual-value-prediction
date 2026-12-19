import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app import ui
from vrv import theme as T
from vrv.predict import coverage_caveat, explain, predict_with_range, to_frame

ui.setup("Value my car")
ui.banner(ui.DATA_CAVEAT)

cat = ui.catalogue()
labels = {ui.model_label(r): r for r in cat.to_dict("records")}

left, right = st.columns([1, 1.25], gap="large")
with left:
    choice = st.selectbox("Model", list(labels), index=list(labels).index("BMW 5 Series")
                          if "BMW 5 Series" in labels else 0,
                          help="Only models with at least 20 listings in the data are offered.")
    r = labels[choice]
    age = st.slider("Age (years)", 0, 20, min(max(5, r["min_age"]), r["max_age"]))
    km = st.number_input("Kilometres driven", min_value=0, max_value=500_000,
                         value=int(round(r["median_km_per_year"] * max(age, 1), -3)), step=1000)
    c1, c2 = st.columns(2)
    fuel = c1.selectbox("Fuel", r["fuel_types"], index=r["fuel_types"].index(r["fuel_type"]))
    gear = c2.selectbox("Gearbox", r["transmission_types"],
                        index=r["transmission_types"].index(r["transmission_type"]))
    seller = st.radio("Seller", ["Dealer", "Individual", "Trustmark Dealer"], horizontal=True)
    with st.expander("Engine and specification (pre-filled with this model's typical values)"):
        engine = st.number_input("Engine (cc)", 600, 8000, int(r["engine"]), step=50)
        power = st.number_input("Maximum power (bhp)", 30.0, 1000.0, float(r["max_power"]), step=5.0)
        mileage = st.number_input("Fuel efficiency (km per litre)", 2.0, 40.0, float(r["mileage"]), step=0.5)
        seats = st.number_input("Seats", 2, 10, int(r["seats"]))

warnings = []
if not (r["min_age"] <= age <= r["max_age"]):
    warnings.append(f"Most {choice} listings are {r['min_age']}–{r['max_age']} years old. "
                    "Outside that span the estimate is an extrapolation.")
if km / max(age, 1) > 100_000:
    st.error("That is more than 100,000 km per year, which the cleaning rules treat as impossible. "
             "Check the kilometres.")
    st.stop()

car = dict(brand=r["brand"], model=r["model"], vehicle_age=age, km_driven=km, seller_type=seller,
           fuel_type=fuel, transmission_type=gear, mileage=mileage, engine=engine, max_power=power, seats=seats)
X = to_frame(car)
art = ui.artifact()
pr = predict_with_range(X, art).iloc[0]
sv = explain(X, art).iloc[0]

with right:
    st.markdown(f'<div class="vr-sub">Estimated asking price for a {age}-year-old {choice}</div>'
                f'<div class="vr-price">{ui.inr(pr.predicted_price)}</div>'
                f'<div class="vr-sub">80% range {ui.inr(pr.range_low)} to {ui.inr(pr.range_high)}'
                f', based on {r["listings"]} listings of this model</div>', unsafe_allow_html=True)
    ui.range_bar(pr.range_low, pr.predicted_price, pr.range_high)
    for w in warnings:
        st.warning(w)
    ui.note(coverage_caveat())

    st.subheader("What moved this estimate")
    names = {"vehicle_age": "Age", "km_driven": "Kilometres", "model": "Model", "brand": "Brand",
             "engine": "Engine size", "max_power": "Power", "mileage": "Fuel efficiency", "seats": "Seats",
             "fuel_type": "Fuel", "transmission_type": "Gearbox", "seller_type": "Seller"}
    contrib = sv.drop("base_value")
    pct = (np.exp(contrib) - 1) * 100
    order = contrib.abs().sort_values().index[-8:]
    fig = go.Figure(go.Bar(
        x=pct[order], y=[names[k] for k in order], orientation="h",
        marker=dict(color=[T.ACCENT if v >= 0 else T.CONTEXT for v in pct[order]], cornerradius=4),
        hovertemplate="%{y}: %{x:+.1f}%<extra></extra>", text=[f"{v:+.0f}%" for v in pct[order]],
        textposition="outside", textfont=dict(color=T.TEXT), cliponaxis=False))
    fig.add_vline(x=0, line=dict(color=T.MUTED, width=1))
    lo, hi = float(min(pct[order].min(), 0)), float(max(pct[order].max(), 0))
    pad = 0.22 * (hi - lo or 1)
    fig.update_xaxes(ticksuffix="%", title="Effect on this estimate", range=[lo - pad, hi + pad])
    T.style(fig, height=330)
    fig.update_layout(margin=dict(l=10, r=40, t=10, b=40))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    ui.note(f"Starting point: {ui.inr(float(np.exp(sv.base_value)))}, the model's average across luxury training "
            "cars. Each bar is a SHAP value: how far that input moved this estimate, in percent, compared with "
            "that average. SHAP describes "
            "how the model uses the inputs; it does not prove that changing one would change the price.")

st.subheader("Similar listings in the data")
from vrv.predict import similar_listings  # noqa: E402

sim = similar_listings(r["brand"], r["model"], age, max_rows=10)
if sim.empty:
    st.info(f"No {choice} listings within a year of age {age}. Try an age between {r['min_age']} and "
            f"{r['max_age']}.")
else:
    st.dataframe(sim.assign(**{"Asking price": sim.selling_price.map(ui.inr)})[
        ["vehicle_age", "km_driven", "fuel_type", "transmission_type", "seller_type", "Asking price"]].rename(
        columns={"vehicle_age": "Age", "km_driven": "Km", "fuel_type": "Fuel", "transmission_type": "Gearbox",
                 "seller_type": "Seller"}), hide_index=True, use_container_width=True,
        column_config={"Km": st.column_config.NumberColumn(format="%d")})
    ui.note(f"Up to 10 historical {choice} listings aged {max(age - 1, 0)} to {age + 1} years, closest age first. "
            "These are past asking prices, not live offers, and differ in trim and condition.")
