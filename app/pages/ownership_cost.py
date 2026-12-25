import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import ui
from vrv import theme as T
from vrv.plan import ownership_cost
from vrv.predict import predict_with_range, to_frame
from vrv.report_pdf import ownership_pdf

ui.setup("Ownership cost",
         "What a car would cost you over the years you keep it: loan instalments, interest, your own running "
         "costs, and its estimated value when you sell. You enter the loan and running costs; only the car's "
         "value comes from the model.")

left, right = st.columns([1, 1.25], gap="large")
with left:
    st.markdown("**The car you are buying**")
    car, r, warnings = ui.car_form("oc", compact=True)
if any(w.startswith("ERROR") for w in warnings):
    st.error("That is more than 100,000 km per year, which the cleaning rules treat as impossible.")
    st.stop()

art = ui.artifact()
estimate = float(predict_with_range(to_frame(car), art).iloc[0].predicted_price)
with right:
    st.markdown("**Price and loan**")
    a, b = st.columns(2)
    price_lakh = a.number_input("Purchase price (₹ lakh)", 1.0, 500.0, round(estimate / 1e5, 1), step=0.5,
                                key=f"oc_price_{car['brand']}_{car['model']}_{car['vehicle_age']}",
                                help="Pre-filled with the model's estimate for this car. Change it to the real price.")
    down_pct = b.slider("Down payment (%)", 0, 100, 20, step=5, key="oc_down")
    a, b = st.columns(2)
    rate = a.number_input("Loan interest rate (% a year)", 0.0, 30.0, 9.5, step=0.25, key="oc_rate",
                          help="Your lender's rate. No rate is assumed from any outside source.")
    months = b.select_slider("Loan length (months)", [12, 24, 36, 48, 60, 72, 84], value=60, key="oc_months")
    st.markdown("**Keeping it**")
    a, b = st.columns(2)
    years = a.select_slider("Years you plan to keep it", [1, 2, 3, 4, 5, 6, 7], value=5, key="oc_years")
    kpy = b.slider("Kilometres per year", 0, 40000, 10000, step=1000, key="oc_kpy")
    running_lakh = st.number_input("Your running costs per year: insurance, servicing, fuel (₹ lakh)", 0.0, 50.0,
                                   0.0, step=0.25, key="oc_running",
                                   help="Your own figure. The data has no running costs, so the default is zero.")
    for w in warnings:
        st.warning(w)

price = price_lakh * 1e5
plan = ownership_cost(car, price, price * down_pct / 100, rate, months, years=years, km_per_year=kpy,
                      running_cost_per_year=running_lakh * 1e5, art=art)
end = plan.iloc[-1]
total_interest = plan.attrs["emi"] * months - plan.attrs["principal"]

k = st.columns(4)
ui.stat(k[0], ui.inr(plan.attrs["emi"]) if plan.attrs["principal"] > 0 else "No loan", "monthly instalment (EMI)")
ui.stat(k[1], ui.inr(total_interest), f"interest over the full {months}-month loan")
ui.stat(k[2], ui.inr(end.net_cost_if_sold), f"net cost after {years} yr if sold at the estimate")
ui.stat(k[3], ui.inr(end.net_cost_if_sold / (12 * years)), "net cost per month of ownership")

st.subheader("Estimated value against what you still owe")
fig = go.Figure()
x = plan.years_from_now
fig.add_trace(go.Scatter(x=list(x) + list(x[::-1]), y=list(plan.range_high / 1e5) + list(plan.range_low[::-1] / 1e5),
                         mode="lines", fill="toself", fillcolor=T.ACCENT_FILL, line=dict(width=0), hoverinfo="skip",
                         name="80% range of value"))
fig.add_trace(go.Scatter(x=x, y=plan.estimated_value / 1e5, mode="lines+markers", name="Estimated value",
                         line=dict(color=T.ACCENT, width=2), marker=dict(size=8),
                         customdata=[ui.inr(v) for v in plan.estimated_value],
                         hovertemplate="Year %{x}: value %{customdata}<extra></extra>"))
fig.add_trace(go.Scatter(x=x, y=plan.loan_balance / 1e5, mode="lines+markers", name="Loan still owed",
                         line=dict(color=T.SERIES2, width=2, dash="dot"), marker=dict(size=8, symbol="square"),
                         customdata=[ui.inr(v) for v in plan.loan_balance],
                         hovertemplate="Year %{x}: owed %{customdata}<extra></extra>"))
fig.update_xaxes(title="Years from now", dtick=1)
fig.update_yaxes(title="₹ lakh", rangemode="tozero")
T.style(fig, height=340)
fig.update_layout(legend=dict(orientation="h", y=1.12, x=0))
ui.plot(fig)

under = plan[plan.loan_balance > plan.estimated_value]
if plan.attrs["principal"] == 0:
    st.info("No loan: the car is yours outright from day one.")
elif under.empty:
    st.success("In every year shown, the estimated value is above the loan still owed, so selling would clear "
               "the loan.")
else:
    yrs = ", ".join(str(int(y)) for y in under.years_from_now)
    st.warning(f"In year {yrs}, the loan still owed is above the car's estimated value. Selling then would not "
               "clear the loan on its own. A larger down payment or a shorter loan reduces this.")

st.subheader("Year by year")
table = pd.DataFrame({
    "Year": plan.years_from_now, "Age": plan.vehicle_age, "Km": plan.km_driven,
    "Estimated value": plan.estimated_value.map(ui.inr), "Loan owed": plan.loan_balance.map(ui.inr),
    "Equity": plan.equity.map(ui.inr), "Cash paid so far": plan.cash_paid.map(ui.inr),
    "Interest so far": plan.interest_paid.map(ui.inr), "Net cost if sold": plan.net_cost_if_sold.map(ui.inr),
})
st.dataframe(table, hide_index=True, width="stretch",
             column_config={"Km": st.column_config.NumberColumn(format="%d")})
verdict = ("No loan: the car is yours outright from day one." if plan.attrs["principal"] == 0 else
           "In every year shown, the estimated value is above the loan still owed." if under.empty else
           f"In year {', '.join(str(int(y)) for y in under.years_from_now)}, the loan still owed is above the "
           "car's estimated value; selling then would not clear the loan on its own.")
pdf = ownership_pdf(
    car, ui.model_label(r),
    [["Purchase price", ui.inr(price)], ["Down payment", f"{down_pct}% ({ui.inr(price * down_pct / 100)})"],
     ["Loan", f"{ui.inr(plan.attrs['principal'])} at {rate:.2f}% for {months} months"],
     ["Years kept / km per year", f"{years} / {kpy:,}"], ["Your running costs per year", ui.inr(running_lakh * 1e5)]],
    [(ui.inr(plan.attrs["emi"]) if plan.attrs["principal"] > 0 else "No loan", "monthly instalment (EMI)"),
     (ui.inr(total_interest), f"interest over the {months}-month loan"),
     (ui.inr(end.net_cost_if_sold), f"net cost after {years} yr if sold"),
     (ui.inr(end.net_cost_if_sold / (12 * years)), "net cost per month")],
    [[str(int(p.years_from_now)), ui.inr(p.estimated_value), ui.inr(p.loan_balance), ui.inr(p.equity),
      ui.inr(p.cash_paid), ui.inr(p.interest_paid), ui.inr(p.net_cost_if_sold)] for p in plan.itertuples()],
    verdict,
    [ui.DATA_CAVEAT, "Loan terms and running costs are your own inputs; fees, taxes and registration are not included.",
     "Net cost if sold = cash paid + loan still owed - the car's estimated value.",
     "Future values are what older listings ask in the same data, not a forecast."])
d1, d2 = st.columns(2)
d1.download_button("Download this plan (PDF)", pdf, file_name="ownership_cost.pdf", mime="application/pdf",
                   type="primary", key="oc_pdf")
d2.download_button("Download as CSV", plan.round(0).to_csv(index=False), file_name="ownership_cost.csv",
                   mime="text/csv", key="oc_csv")
ui.note("Net cost if sold = down payment + instalments paid + your running costs + loan still owed − the car's "
        "estimated value. Year 0 shows the gap between the price you pay and the model's estimate. The loan uses "
        "the standard reducing-balance EMI formula with your rate; processing fees, taxes and registration are "
        "not included. Future values are what older listings ask in the same data, not a forecast.")
