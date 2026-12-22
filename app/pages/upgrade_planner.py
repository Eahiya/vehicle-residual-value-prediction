import plotly.graph_objects as go
import streamlit as st

from app import ui
from vrv import theme as T
from vrv.plan import upgrade_plan

ui.setup("Upgrade planner",
         "Thinking of trading your car for another model? See the money you would need to add today, and how "
         "that gap grows each year you wait while your own car ages.")

left, right = st.columns([1, 1.25], gap="large")
with left:
    st.markdown("**Your car today**")
    car, r, warnings = ui.car_form("up", default_model="Mercedes-Benz C-Class", default_age=6, compact=True)
if any(w.startswith("ERROR") for w in warnings):
    st.error("That is more than 100,000 km per year, which the cleaning rules treat as impossible.")
    st.stop()

cat = ui.catalogue()
labels = {ui.model_label(t): t for t in cat.to_dict("records")}
names = list(labels)
with right:
    st.markdown("**The car you want**")
    target_name = st.selectbox("Model", names, index=names.index("BMW X5") if "BMW X5" in names else 0,
                               key="up_target")
    t = labels[target_name]
    t_age = st.slider("Its age when you buy it (years)", int(t["min_age"]), int(t["max_age"]),
                      min(max(3, int(t["min_age"])), int(t["max_age"])), key=f"up_tage_{target_name}")
    a, b = st.columns(2)
    kpy = a.slider("Kilometres per year (both cars)", 0, 40000, 10000, step=1000, key="up_kpy")
    years = b.select_slider("Years you might wait", [1, 2, 3, 4, 5], value=3, key="up_years")
    for w in warnings:
        st.warning(w)

if target_name == ui.model_label(r) and t_age >= car["vehicle_age"]:
    st.info("The target is the same model and not younger than your car, so there is nothing to upgrade.")
    st.stop()

plan = upgrade_plan(car, t["brand"], t["model"], t_age, years=years, km_per_year=kpy, art=ui.artifact())
now, last = plan.iloc[0], plan.iloc[-1]
per_year = (last.gap - now.gap) / years

k = st.columns(4)
ui.stat(k[0], ui.inr(now.your_car_value), "your car's estimated value today")
ui.stat(k[1], ui.inr(now.target_price), f"a {t_age}-year-old {target_name}")
ui.stat(k[2], ui.inr(now.gap) if now.gap > 0 else "None", "to add if you switch today")
ui.stat(k[3], f"+{ui.inr(per_year)}", "extra needed per year you wait")

fig = go.Figure()
x = list(plan.years_from_now)
fig.add_trace(go.Scatter(x=x + x[::-1], y=list(plan.target_high / 1e5) + list(plan.target_low[::-1] / 1e5),
                         mode="lines", fill="toself", fillcolor="rgba(58,64,73,0.10)", line=dict(width=0), hoverinfo="skip",
                         showlegend=False))
fig.add_trace(go.Scatter(x=x, y=plan.target_price / 1e5, mode="lines", name=f"{t_age}-yr {target_name}",
                         line=dict(color=T.SERIES2, width=2, dash="dot"),
                         hovertemplate="Target: ₹%{y:.1f} lakh<extra></extra>"))
fig.add_trace(go.Scatter(x=x + x[::-1], y=list(plan.your_car_high / 1e5) + list(plan.your_car_low[::-1] / 1e5),
                         mode="lines", fill="toself", fillcolor=T.ACCENT_FILL, line=dict(width=0), hoverinfo="skip",
                         showlegend=False))
fig.add_trace(go.Scatter(x=x, y=plan.your_car_value / 1e5, mode="lines+markers", name="Your car",
                         line=dict(color=T.ACCENT, width=2), marker=dict(size=8),
                         customdata=[ui.inr(g) for g in plan.gap],
                         hovertemplate="Year %{x}: your car ₹%{y:.1f} lakh, gap %{customdata}<extra></extra>"))
for p in plan.itertuples():
    fig.add_annotation(x=p.years_from_now, y=(p.target_price + p.your_car_value) / 2e5, text=ui.inr(p.gap),
                       showarrow=False, font=dict(size=11, color=T.MUTED), xshift=0, bgcolor=T.SURFACE)
fig.update_xaxes(title="Years from now", dtick=1)
fig.update_yaxes(title="Estimated asking price (₹ lakh)", rangemode="tozero")
T.style(fig, height=360)
fig.update_layout(legend=dict(orientation="h", y=1.12, x=0))
ui.plot(fig)
ui.note("Lines are estimates; shaded bands are each car's 80% range. The number between the lines is the gap. "
        f"The target's price stays flat because a {t_age}-year-old {target_name} is estimated at the same price "
        "whenever you buy it in this data; your car's value falls as it ages and adds kilometres.")

lo = now.target_low - now.your_car_high
hi = now.target_high - now.your_car_low
st.markdown(f"Today's gap could reasonably be anywhere from **{ui.inr(max(lo, 0))}** to **{ui.inr(hi)}**, "
            "combining both cars' 80% ranges. Dealer trade-in offers are usually below asking prices, so expect "
            "to add more if you trade in rather than sell yourself.")
ui.note("This compares listings of different ages at one point in time; it is not a forecast of future prices, "
        "and it says nothing about which car is better for you. Asking prices, not trade-in offers.")
