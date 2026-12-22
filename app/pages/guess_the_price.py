import random
import statistics

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import ui
from vrv import theme as T
from vrv.plan import abs_pct_error, guess_pool

ui.setup("Guess the price",
         "A real listing from the data, without its price. Guess the asking price, then see how close you came "
         "and how close the model came. The model's estimate for each listing was made without seeing it.")

pool = guess_pool(ui.oof())
ss = st.session_state
if "gp_order" not in ss:
    ss.gp_order = random.sample(range(len(pool)), len(pool))
    ss.gp_pos, ss.gp_history, ss.gp_guess = 0, [], None

row = pool.iloc[ss.gp_order[ss.gp_pos % len(pool)]]

left, right = st.columns([1, 1.25], gap="large")
with left:
    st.markdown(f'<div class="vr-sub">Listing {ss.gp_pos + 1}</div>', unsafe_allow_html=True)
    st.markdown(f"### {row.vehicle_age}-year-old {row.brand} {row.model}")
    facts = [("Kilometres", f"{row.km_driven:,}"), ("Fuel", row.fuel_type), ("Gearbox", row.transmission_type),
             ("Seller", row.seller_type), ("Engine", f"{int(row.engine)} cc"), ("Power", f"{row.max_power:.0f} bhp"),
             ("Seats", str(int(row.seats)))]
    st.markdown("| Detail | Value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in facts))
    if ss.gp_guess is None:
        with st.form("gp_form"):
            guess = st.number_input("Your guess (₹ lakh)", min_value=1.0, max_value=500.0, value=20.0, step=0.5,
                                    key="gp_input")
            if st.form_submit_button("Reveal the price", type="primary"):
                actual, model = float(row.selling_price), float(row.oof_predicted_price)
                ss.gp_guess = guess * 1e5
                ss.gp_history.append({"round": ss.gp_pos + 1, "car": f"{row.vehicle_age}-yr {row.brand} {row.model}",
                                      "actual": actual, "you": ss.gp_guess, "model": model,
                                      "you_err": abs_pct_error(ss.gp_guess, actual),
                                      "model_err": abs_pct_error(model, actual)})
                st.rerun()

with right:
    if ss.gp_guess is not None:
        h = ss.gp_history[-1]
        winner = ("You were closer" if h["you_err"] < h["model_err"] else
                  "The model was closer" if h["model_err"] < h["you_err"] else "A tie")
        st.markdown(f'<div class="vr-sub">Asking price in the listing</div>'
                    f'<div class="vr-price">{ui.inr(h["actual"])}</div>'
                    f'<div class="vr-verdict">{winner}</div>', unsafe_allow_html=True)
        c = st.columns(2)
        ui.stat(c[0], ui.inr(h["you"]), f"your guess, {h['you_err']:.0f}% off")
        ui.stat(c[1], ui.inr(h["model"]), f"model estimate, {h['model_err']:.0f}% off")
        ui.range_bar(float(row.oof_range_low), h["model"], float(row.oof_range_high), asking=h["actual"])
        ui.note("Short gold mark: the model's estimate. Tall black mark: the real asking price. Shaded bar: the "
                "model's 80% range for this listing.")
        if st.button("Next car", type="primary", key="gp_next"):
            ss.gp_pos += 1
            ss.gp_guess = None
            st.rerun()
    else:
        st.info("Make your guess on the left. Prices are historical asking prices from the data, which has no "
                "collection date, so think of the market at that time rather than today.")

hist = pd.DataFrame(ss.gp_history)
if len(hist):
    st.subheader("Scoreboard")
    k = st.columns(4)
    ui.stat(k[0], str(len(hist)), "cars guessed")
    ui.stat(k[1], f"{statistics.median(hist.you_err):.0f}%", "your typical miss (median)")
    ui.stat(k[2], f"{statistics.median(hist.model_err):.0f}%", "the model's typical miss (median)")
    ui.stat(k[3], f"{int((hist.you_err < hist.model_err).sum())} of {len(hist)}", "rounds you beat the model")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["round"], y=hist.you_err, mode="markers+lines", name="You",
                             line=dict(color=T.ACCENT, width=2), marker=dict(size=9),
                             customdata=hist.car, hovertemplate="%{customdata}: you %{y:.0f}% off<extra></extra>"))
    fig.add_trace(go.Scatter(x=hist["round"], y=hist.model_err, mode="markers+lines", name="Model",
                             line=dict(color=T.SERIES2, width=2, dash="dot"), marker=dict(size=9, symbol="square"),
                             customdata=hist.car, hovertemplate="%{customdata}: model %{y:.0f}% off<extra></extra>"))
    fig.update_xaxes(title="Round", dtick=1)
    fig.update_yaxes(title="Miss (% of asking price)", rangemode="tozero")
    T.style(fig, height=280)
    fig.update_layout(legend=dict(orientation="h", y=1.15, x=0))
    ui.plot(fig)
    ui.note(f"Listings come at random from the {len(pool):,} listings of models with at least 20 listings. "
            "Misses are measured against the listed asking price, not a confirmed sale price.")
