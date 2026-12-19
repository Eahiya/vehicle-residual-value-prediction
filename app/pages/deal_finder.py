import streamlit as st

from app import ui
from vrv import config as C

ui.setup("Deal finder")
ui.banner("Historical listings from the dataset, not live offers. Each listing is compared with an "
          "out-of-fold estimate: a model that never saw that listing during training. "
          + ui.DATA_CAVEAT)

df = ui.oof()
df = df[df.model_listings >= C.MIN_LISTINGS].copy()
df["car"] = df.brand + " " + df.model
m = ui.metrics()["out_of_fold"]

c1, c2, c3 = st.columns([1.4, 1, 1], gap="medium")
models = c1.multiselect("Models", sorted(df.car.unique()), placeholder="All models with 20+ listings")
flag = c2.selectbox("Show", ["Looks underpriced", "Looks overpriced", "All listings"])
max_age = c3.slider("Maximum age (years)", 0, int(df.vehicle_age.max()), int(df.vehicle_age.max()))

v = df[df.vehicle_age <= max_age]
if models:
    v = v[v.car.isin(models)]
if flag != "All listings":
    v = v[v.flag == flag.lower()]
asc = flag != "Looks overpriced"
v = v.sort_values("price_vs_estimate_pct", ascending=asc)

s1, s2, s3 = st.columns(3)
for col, lab, val in [(s1, "listings match", len(v)),
                      (s2, "look underpriced in total", int((df.flag == "looks underpriced").sum())),
                      (s3, "look overpriced in total", int((df.flag == "looks overpriced").sum()))]:
    col.markdown(f'<div class="vr-stat"><b>{val:,}</b><span>{lab}</span></div>', unsafe_allow_html=True)

if v.empty:
    st.info("No listings match these filters. Widen the age limit or pick more models.")
    st.stop()

out = v.assign(**{
    "Asking price": v.selling_price.map(ui.inr),
    "Estimate": v.oof_predicted_price.map(ui.inr),
    "80% range": [f"{ui.inr(lo)} to {ui.inr(hi)}" for lo, hi in zip(v.oof_range_low, v.oof_range_high, strict=False)],
    "vs estimate": v.price_vs_estimate_pct.map(lambda x: f"{x:+.0f}%"),
    "flag": v.flag.map({"looks underpriced": "Under", "looks overpriced": "Over", "within range": "Within"}),
})[["car", "Asking price", "Estimate", "vs estimate", "flag", "vehicle_age", "km_driven", "fuel_type",
    "seller_type", "80% range"]].rename(columns={"car": "Car", "vehicle_age": "Age", "km_driven": "Km",
                                            "fuel_type": "Fuel", "seller_type": "Seller", "flag": "Range"})
st.dataframe(out, hide_index=True, use_container_width=True, height=520,
             column_config={"Km": st.column_config.NumberColumn(format="%d")})
st.download_button("Download these listings (CSV)", v.drop(columns=["car"]).to_csv(index=False),
                   file_name="deal_finder_listings.csv", mime="text/csv")
ui.note(f"A listing is flagged when its asking price falls outside the 80% range around its estimate. "
        f"Across all {m['n']:,} luxury listings, {m['oof_range_coverage']:.0%} fall inside their range, so some "
        "flags are expected by chance alone. A flag is a prompt to look closer (condition, trim, history), "
        "not proof of a bargain.")
