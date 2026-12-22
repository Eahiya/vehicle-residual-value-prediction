"""Entry point: streamlit run streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import streamlit as st  # noqa: E402

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Luxury car values", page_icon=str(ROOT / "app/assets/icon.svg"), layout="wide",
                   initial_sidebar_state="auto")
st.logo(str(ROOT / "app/assets/wordmark.svg"), size="large", icon_image=str(ROOT / "app/assets/icon.svg"))

P = "app/pages/"
pages = {
    "": [st.Page(P + "home.py", title="Home", default=True)],
    "Value a car": [
        st.Page(P + "value_my_car.py", title="Value My Car"),
        st.Page(P + "check_listing.py", title="Check a Listing"),
        st.Page(P + "compare_cars.py", title="Compare Cars"),
        st.Page(P + "batch_valuation.py", title="Batch Valuation"),
    ],
    "Plan a purchase": [
        st.Page(P + "budget_finder.py", title="Budget Finder"),
        st.Page(P + "ownership_cost.py", title="Ownership Cost"),
        st.Page(P + "upgrade_planner.py", title="Upgrade Planner"),
        st.Page(P + "shortlist.py", title="Shortlist"),
    ],
    "Market": [
        st.Page(P + "value_over_time.py", title="Value Over Time"),
        st.Page(P + "price_map.py", title="Price Map"),
        st.Page(P + "deal_finder.py", title="Deal Finder"),
        st.Page(P + "market_explorer.py", title="Market Explorer"),
        st.Page(P + "guess_the_price.py", title="Guess the Price"),
    ],
    "Trust and limits": [
        st.Page(P + "model_performance.py", title="Model Performance"),
        st.Page(P + "method_and_limits.py", title="Method and Limits"),
    ],
}
st.navigation(pages).run()
