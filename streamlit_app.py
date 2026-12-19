"""Entry point: streamlit run streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import streamlit as st  # noqa: E402

st.set_page_config(page_title="Luxury Car Residual Value", page_icon="◆", layout="wide",
                   initial_sidebar_state="auto")

pages = [
    st.Page("app/pages/value_my_car.py", title="Value My Car", default=True),
    st.Page("app/pages/value_over_time.py", title="Value Over Time"),
    st.Page("app/pages/deal_finder.py", title="Deal Finder"),
    st.Page("app/pages/method_and_limits.py", title="Method and Limits"),
]
st.navigation(pages).run()
