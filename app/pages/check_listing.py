import streamlit as st

from app import ui
from vrv.predict import coverage_caveat, explain, price_check, to_frame

ui.setup("Check a listing",
         "Seen a used luxury car for sale? Enter its details and asking price to see how it compares "
         "with the model's estimate.")

left, right = st.columns([1, 1.25], gap="large")
with left:
    car, r, warnings = ui.car_form("chk", from_link=True)
    asking_lakh = st.number_input("Asking price (₹ lakh)", min_value=1.0, max_value=500.0, step=0.5,
                                  value=ui.link_value("price", float, lambda v: 1 <= v <= 500) or 25.0,
                                  key="chk_price")
if any(w.startswith("ERROR") for w in warnings):
    st.error("That is more than 100,000 km per year, which the cleaning rules treat as impossible.")
    st.stop()

art = ui.artifact()
res = price_check(car, asking_lakh * 1e5, art)
verdicts = {
    "above range": ("Asks more than similar listings", "The asking price is above the 80% range. There may be "
                    "a reason (low km, rare trim, top condition), so ask the seller what justifies it."),
    "below range": ("Asks less than similar listings", "The asking price is below the 80% range. Check the "
                    "car carefully: accident history, service records, ownership and loan status."),
    "within range": ("In line with similar listings", "The asking price sits inside the 80% range for cars "
                     "like this."),
}
title, advice = verdicts[res["verdict"]]
with right:
    st.markdown(f'<div class="vr-sub">{car["vehicle_age"]}-year-old {ui.model_label(r)}, '
                f'{car["km_driven"]:,} km</div><div class="vr-verdict">{title}</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    ui.stat(c1, ui.inr(res["asking_price"]), "asking price")
    ui.stat(c2, ui.inr(res["predicted_price"]), "model estimate")
    ui.stat(c3, f"{res['difference_pct']:+.0f}%", "asking vs estimate")
    ui.range_bar(res["range_low"], res["predicted_price"], res["range_high"], asking=res["asking_price"])
    ui.shortlist_button(car, res["predicted_price"], res["range_low"], res["range_high"],
                        asking=res["asking_price"], key="chk_add")
    ui.share_link(car, price=asking_lakh)
    st.markdown(f"80% range for this car: **{ui.inr(res['range_low'])} to {ui.inr(res['range_high'])}**. "
                "The short gold mark is the estimate; the tall black mark is the asking price.")
    st.write(advice)
    ui.note(f"How unusual is this gap? Among {ui.calibration_size()} held-out calibration listings, "
            f"{res['share_of_listings_at_least_as_far']:.0%} were at least this far from their own estimate. "
            + coverage_caveat())
    for w in warnings:
        st.warning(w)

st.subheader("Why the estimate is what it is")
ui.plot(ui.shap_chart(explain(to_frame(car), art).iloc[0]))
ui.note("SHAP contributions, in percent, compared with the average luxury car in the training data. They show "
        "how the model uses each input, not cause and effect. The model cannot see condition, trim, colour, "
        "city or service history, which often explain a gap.")
