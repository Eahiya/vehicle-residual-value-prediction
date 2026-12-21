import streamlit as st

from app import ui

ui.setup("Used luxury car values in India")
m, a = ui.metrics(), ui.analysis()
o, conf = m["test"]["overall"], m["conformal"]
st.markdown(f"Estimate the asking price of a used luxury car, see how asking prices differ with age and "
            f"kilometres, and spot listings that look over- or underpriced. Built on "
            f"**{m['data']['luxury_rows']:,} cleaned CarDekho listings** across "
            f"{len(a['regression_brands'])} brands with enough data to model.")
ui.banner(ui.DATA_CAVEAT + " Value-by-age figures compare different cars at one time; they are not forecasts.")

k = st.columns(4)
ui.stat(k[0], f"{m['data']['luxury_rows']:,}", "luxury listings")
ui.stat(k[1], f"{len(ui.catalogue())}", "models with 20+ listings")
ui.stat(k[2], f"{o['mdape_pct']['value']:.0f}%", "median test error")
ui.stat(k[3], f"{conf['test_coverage']:.0%}", "of test prices inside the 80% range")

st.subheader("Value a car")
c = st.columns(2, gap="large")
with c[0]:
    st.page_link("app/pages/value_my_car.py", label="Value my car")
    ui.note("Price estimate, 80% range, what moved it, and what it may ask if you keep it.")
    st.page_link("app/pages/check_listing.py", label="Check a listing")
    ui.note("Enter a car you've seen and its asking price; see whether it is in line with similar listings.")
with c[1]:
    st.page_link("app/pages/compare_cars.py", label="Compare cars")
    ui.note("Two or three cars side by side, with ranges and drivers.")
    st.page_link("app/pages/batch_valuation.py", label="Batch valuation")
    ui.note("Upload a CSV of cars and download estimates for all of them.")

st.subheader("Understand the market")
c = st.columns(2, gap="large")
with c[0]:
    st.page_link("app/pages/value_over_time.py", label="Value over time")
    ui.note("Estimated value by age for up to three models, with the real listings behind them.")
    st.page_link("app/pages/market_explorer.py", label="Market explorer")
    ui.note("Filter every listing; prices by age and model; brand value retention; SQL answers.")
with c[1]:
    st.page_link("app/pages/deal_finder.py", label="Deal finder")
    ui.note("Historical listings ranked against estimates from a model that never saw them.")

st.subheader("Trust and limits")
c = st.columns(2, gap="large")
with c[0]:
    st.page_link("app/pages/model_performance.py", label="Model performance")
    ui.note("Test results with confidence intervals, errors by brand, range coverage.")
with c[1]:
    st.page_link("app/pages/method_and_limits.py", label="Method and limits")
    ui.note("Data, cleaning, model choice and what this app cannot tell you.")

st.subheader("Headline finding")
st.markdown(a["chart_titles"]["01"] + ". Several brands' intervals overlap; see Market explorer.")
