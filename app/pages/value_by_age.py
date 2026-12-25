import streamlit as st

from app import ui
from app.views import price_map, value_over_time

ui.setup("Value by age",
         "How estimated asking prices differ with age and kilometres. Compare several models, or map one model "
         "across every age and kilometre combination. Not a forecast for any particular car.")

t1, t2 = st.tabs(["Compare models", "Age and kilometres map"])
with t1:
    ui.lede(value_over_time.LEDE)
    value_over_time.render()
with t2:
    ui.lede(price_map.LEDE)
    price_map.render()
