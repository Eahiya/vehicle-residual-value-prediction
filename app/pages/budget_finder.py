import plotly.graph_objects as go
import streamlit as st

from app import ui
from vrv import theme as T
from vrv.predict import budget_options

ui.setup("Budget finder",
         "Enter a budget to see which luxury models fit, the youngest age each one is listed at for that "
         "money, and how much value it would lose while you keep it.")

c1, c2, c3 = st.columns([1.2, 1.2, 1], gap="medium")
budget_lakh = c1.number_input("Budget (₹ lakh)", min_value=3.0, max_value=300.0, value=30.0, step=1.0, key="bf_budget")
kpy = c2.slider("Kilometres you expect to drive per year", 0, 40000, 10000, step=1000, key="bf_kpy")
years = c3.select_slider("Years you plan to keep it", [1, 2, 3, 4, 5], value=3, key="bf_years")


@st.cache_data(show_spinner="Valuing every model…")
def options(budget: float, kpy: int, years: int):
    return budget_options(budget, kpy, years, ui.artifact())


opts = options(budget_lakh * 1e5, kpy, years)
if opts.empty:
    st.warning(f"No supported model's typical specification is listed at or under {ui.inr(budget_lakh * 1e5)} "
               "within the ages the data covers. Try a higher budget.")
    st.stop()

sort = st.radio("Sort by", ["Youngest car for the money", "Least value lost per year", "Most budget left"],
                horizontal=True, key="bf_sort")
key, asc = {"Youngest car for the money": ("buy_age", True), "Least value lost per year": ("value_lost_per_year", True),
            "Most budget left": ("budget_left", False)}[sort]
opts = opts.sort_values([key, "value_lost_per_year"], ascending=[asc, True]).reset_index(drop=True)

top = opts.iloc[0]
k = st.columns(4)
ui.stat(k[0], f"{len(opts)} of {len(ui.catalogue())}", "models fit this budget")
ui.stat(k[1], f"{opts.buy_age.min()} yrs", "youngest age within budget")
ui.stat(k[2], f"{top.brand} {top.model}", f"top choice by {sort.lower()}")
ui.stat(k[3], ui.inr(top.value_lost_per_year), f"its estimated value lost per year over {years} yr")

# Chart: value lost per year for each option, top option in the accent.
d = opts.iloc[::-1]
names = [f"{b} {m} ({a} yr)" for b, m, a in zip(d.brand, d.model, d.buy_age, strict=True)]
fig = go.Figure(go.Bar(
    x=d.value_lost_per_year / 1e5, y=names, orientation="h",
    marker=dict(color=[T.ACCENT if i == 0 else T.CONTEXT for i in d.index], cornerradius=4),
    customdata=[[ui.inr(p), ui.inr(a), ui.inr(v)] for p, a, v in zip(d.buy_price, d.price_after, d.value_lost_per_year,
                                                                      strict=True)],
    hovertemplate="%{y}<br>Buy at about %{customdata[0]}<br>Worth about %{customdata[1]} after "
                  f"{years} yr<br>%{{customdata[2]}} a year<extra></extra>",
    text=[ui.inr(v) for v in d.value_lost_per_year], textposition="outside", cliponaxis=False))
fig.update_xaxes(title=f"Estimated value lost per year over {years} year{'s' if years > 1 else ''} (₹ lakh)")
T.style(fig, height=110 + 34 * len(d))
fig.update_layout(margin=dict(l=10, r=80, t=20, b=40))
ui.plot(fig)

show = opts.assign(**{
    "Model": opts.brand + " " + opts.model,
    "Buy at age": opts.buy_age,
    "Estimate": opts.buy_price.map(ui.inr),
    "80% range": [f"{ui.inr(lo)} to {ui.inr(hi)}" for lo, hi in zip(opts.buy_low, opts.buy_high, strict=True)],
    f"After {years} yr": opts.price_after.map(ui.inr),
    "Lost per year": opts.value_lost_per_year.map(ui.inr),
    "Lost per km": opts.value_lost_per_km.map(lambda v: f"₹{v:,.0f}"),
    "Budget left": opts.budget_left.map(ui.inr),
    "Listings": opts.listings,
    "Note": opts.beyond_data.map(lambda b: "keeping it goes past the ages in the data" if b else ""),
})
st.dataframe(show[["Model", "Buy at age", "Estimate", "80% range", f"After {years} yr", "Lost per year",
                   "Lost per km", "Budget left", "Listings", "Note"]], hide_index=True, use_container_width=True)
st.download_button("Download these options (CSV)", opts.round(0).to_csv(index=False), file_name="budget_options.csv",
                   mime="text/csv")

ui.note("How this works: for each model with at least 20 listings, the estimate for its typical specification "
        "(dealer seller, your kilometres per year) is checked at every age the data covers; the youngest age at or "
        "under your budget is shown. Value lost is the estimate now minus the estimate for the same car "
        f"{years} year{'s' if years > 1 else ''} older with your extra kilometres. It is depreciation only (no fuel, "
        "insurance, tax or servicing) and it compares older listings at one time, so it is not a forecast.")
ui.note("Why the yearly losses look alike: the model in use (Ridge) applies the same percentage change per year "
        "of age to every model, so cars bought for similar money lose similar amounts. Brand differences in how "
        "value holds are estimated separately in Market explorer, Brand value retention.")
