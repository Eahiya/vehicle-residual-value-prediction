import streamlit as st

from app import ui
from vrv.predict import predict_with_range, to_frame

m, a = ui.metrics(), ui.analysis()
o, conf = m["test"]["overall"], m["conformal"]
ui.setup("What is a used luxury car asking in India?",
         f"Estimates from {m['data']['luxury_rows']:,} cleaned CarDekho listings across "
         f"{len(a['regression_brands'])} brands. Pick a model and an age to try it.",
         ui.DATA_CAVEAT + " Value-by-age figures compare different cars at one time; they are not forecasts.")

# Hero: a working quick valuation. Other inputs use the model's typical values.
cat = ui.catalogue()
labels = {ui.model_label(r): r for r in cat.to_dict("records")}
names = list(labels)
left, right = st.columns([1, 1.35], gap="large")
with left:
    choice = st.selectbox("Model", names, index=names.index("BMW 5 Series") if "BMW 5 Series" in names else 0,
                          key="home_model")
    r = labels[choice]
    age = st.slider("Age (years)", int(r["min_age"]), int(r["max_age"]),
                    min(max(5, int(r["min_age"])), int(r["max_age"])), key="home_age")
    km = int(round(r["median_km_per_year"] * max(age, 1), -3))
    ui.note(f"Assumes {km:,} km (this model's typical {int(r['median_km_per_year']):,} km a year), "
            f"{r['fuel_type'].lower()}, {r['transmission_type'].lower()}, sold by a dealer.")
car = dict(brand=r["brand"], model=r["model"], vehicle_age=age, km_driven=km, seller_type="Dealer",
           fuel_type=r["fuel_type"], transmission_type=r["transmission_type"], mileage=float(r["mileage"]),
           engine=int(r["engine"]), max_power=float(r["max_power"]), seats=int(r["seats"]))
pr = predict_with_range(to_frame(car), ui.artifact()).iloc[0]
with right:
    st.markdown(f'<div class="vr-kicker">A {age}-year-old {choice} is listed at about</div>'
                f'<div class="vr-price">{ui.inr(pr.predicted_price)}</div>'
                f'<div class="vr-sub">80% range {ui.inr(pr.range_low)} to {ui.inr(pr.range_high)}, '
                f'from {r["listings"]} listings of this model</div>', unsafe_allow_html=True)
    ui.range_bar(pr.range_low, pr.predicted_price, pr.range_high)
    st.markdown("")
    st.page_link("app/pages/value_my_car.py", label="Value your exact car, with every detail", width="stretch")

TOOLS = {
    "Value a car": [
        ("app/pages/value_my_car.py", "Value my car",
         "Every detail of your car, what moved the estimate, and a downloadable report."),
        ("app/pages/check_listing.py", "Check a listing",
         "Enter a car you have seen and its asking price to see if it is in line with similar listings."),
        ("app/pages/compare_cars.py", "Compare cars", "Two or three cars side by side, with ranges and drivers."),
        ("app/pages/batch_valuation.py", "Batch valuation", "Upload a CSV of up to 1,000 cars and download estimates."),
    ],
    "Plan a purchase": [
        ("app/pages/budget_finder.py", "Budget finder",
         "Which models fit your budget, the youngest age you can afford, and the value lost while you keep it."),
        ("app/pages/ownership_cost.py", "Ownership cost",
         "Loan instalments, interest, your running costs and the value when you sell, year by year."),
        ("app/pages/upgrade_planner.py", "Upgrade planner",
         "The money to add to switch to another model today, and how the gap grows if you wait."),
        ("app/pages/shortlist.py", "Shortlist", "Cars you saved, side by side, with their ranges and asking prices."),
    ],
    "Understand the market": [
        ("app/pages/value_over_time.py", "Value over time",
         "Estimated value by age for up to three models, with the real listings behind them."),
        ("app/pages/price_map.py", "Price map",
         "One model's estimated price across every age and kilometre combination."),
        ("app/pages/deal_finder.py", "Deal finder",
         "Historical listings ranked against estimates from a model that never saw them."),
        ("app/pages/market_explorer.py", "Market explorer",
         "Filter every listing: prices by age and model, brand value retention, SQL answers."),
        ("app/pages/guess_the_price.py", "Guess the price",
         "A real listing without its price: guess it, then see whether you or the model came closer."),
    ],
    "Trust and limits": [
        ("app/pages/model_performance.py", "Model performance",
         "Test results with confidence intervals, errors by brand, and how often the range holds."),
        ("app/pages/method_and_limits.py", "Method and limits", "Data, cleaning, model choice and what this app cannot tell you."),
    ],
}
for group, tools in TOOLS.items():
    st.markdown(f'<div class="vr-group">{group}</div>', unsafe_allow_html=True)
    cols = st.columns(2, gap="medium")
    for i, (path, label, desc) in enumerate(tools):
        with cols[i % 2]:
            st.page_link(path, label=label, width="stretch")
            st.markdown(f'<p class="vr-tooldesc">{desc}</p>', unsafe_allow_html=True)

st.markdown('<div class="vr-group">How far to trust it</div>', unsafe_allow_html=True)
k = st.columns(4)
ui.stat(k[0], f"{o['mdape_pct']['value']:.0f}%", "median error on held-out test listings")
ui.stat(k[1], f"{m['range']['cv_coverage']:.0%}", "of prices inside the 80% range in cross-validation, "
        "for cheap and pricey cars alike")
ui.stat(k[2], f"{len(cat)}", "models with 20+ listings; rarer models are not offered")
ui.stat(k[3], f"{m['data']['luxury_rows']:,}", "luxury listings after cleaning")
st.markdown("")
ui.note(a["chart_titles"]["01"] + ". Several brands' intervals overlap; see Market explorer.")
