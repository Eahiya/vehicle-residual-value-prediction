import streamlit as st

from app import ui
from vrv import config as C

LEDE = ('Historical listings from the dataset, not live offers. Each listing is compared with an out-of-fold '
        'estimate: a model that never saw that listing during training.')


def render(listings) -> None:
    """Deal finder over already-filtered listings (Market explorer's brand, age, fuel and seller filters)."""
    df = listings[listings.model_listings >= C.MIN_LISTINGS].copy()
    df["car"] = df.brand + " " + df.model

    c1, c2 = st.columns([1.4, 1], gap="medium")
    models = c1.multiselect("Models", sorted(df.car.unique()), key="df_models",
                            placeholder="All models with 20+ listings")
    flag = c2.selectbox("Show", ["Looks underpriced", "Looks overpriced", "All listings"], key="df_flag")

    v = df
    if models:
        v = v[v.car.isin(models)]
    if flag != "All listings":
        v = v[v.flag == flag.lower()]
    asc = flag != "Looks overpriced"
    v = v.sort_values("price_vs_estimate_pct", ascending=asc)

    s1, s2, s3 = st.columns(3)
    for col, lab, val in [(s1, "listings match", len(v)),
                          (s2, "look underpriced (these filters)", int((df.flag == "looks underpriced").sum())),
                          (s3, "look overpriced (these filters)", int((df.flag == "looks overpriced").sum()))]:
        col.markdown(f'<div class="vr-stat"><b>{val:,}</b><span>{lab}</span></div>', unsafe_allow_html=True)

    if v.empty:
        st.info("No listings match these filters. Widen the filters above or pick more models.")
        return

    out = v.assign(**{
        "Asking price": v.selling_price.map(ui.inr),
        "Estimate": v.oof_predicted_price.map(ui.inr),
        "80% range": [f"{ui.inr(lo)} to {ui.inr(hi)}" for lo, hi in zip(v.oof_range_low, v.oof_range_high, strict=False)],
        "vs estimate": v.price_vs_estimate_pct.map(lambda x: f"{x:+.0f}%"),
        "flag": v.flag.map({"looks underpriced": "Under", "looks overpriced": "Over", "within range": "Within"}),
    })[["car", "Asking price", "Estimate", "vs estimate", "flag", "vehicle_age", "km_driven", "fuel_type",
        "seller_type", "80% range"]].rename(columns={"car": "Car", "vehicle_age": "Age", "km_driven": "Km",
                                                "fuel_type": "Fuel", "seller_type": "Seller", "flag": "Range"})
    st.dataframe(out, hide_index=True, width="stretch", height=520,
                 column_config={"Km": st.column_config.NumberColumn(format="%d")})
    st.download_button("Download these listings (CSV)", v.drop(columns=["car"]).to_csv(index=False),
                       file_name="deal_finder_listings.csv", mime="text/csv")
    ui.note("A listing is flagged when its asking price falls outside the 80% range around its estimate. "
            "The range is built to contain about 80% of asking prices, so roughly 1 listing in 5 is flagged by "
            "chance alone. A flag is a prompt to look closer (condition, trim, history), "
            "not proof of a bargain.")
