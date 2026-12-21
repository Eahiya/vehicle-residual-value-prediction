import pandas as pd
import streamlit as st
from pydantic import ValidationError

from api.main import CarIn
from app import ui
from vrv import config as C
from vrv.predict import predict_with_range, to_frame

ui.setup("Batch valuation")
ui.banner("Value many cars at once from a CSV file, for example a dealer's stock list. " + ui.DATA_CAVEAT)

cat = ui.catalogue()
template = pd.DataFrame([
    {"brand": r["brand"], "model": r["model"], "vehicle_age": a, "km_driven": int(r["median_km_per_year"] * a),
     "seller_type": "Dealer", "fuel_type": r["fuel_type"], "transmission_type": r["transmission_type"],
     "mileage": r["mileage"], "engine": int(r["engine"]), "max_power": r["max_power"], "seats": r["seats"],
     "asking_price": ""}
    for r, a in zip(cat.head(3).to_dict("records"), [4, 6, 8], strict=False)])

st.markdown("**1. Get the template.** One row per car. `asking_price` (in rupees) is optional; fill it in to "
            "check listings.")
st.download_button("Download CSV template", template.to_csv(index=False), file_name="cars_template.csv",
                   mime="text/csv")
with st.expander("Allowed values"):
    st.markdown("**Models** (at least 20 listings): " + ", ".join(f"{r['brand']} {r['model']}"
                                                                  for r in cat.to_dict("records")))
    st.markdown("**seller_type**: Dealer, Individual, Trustmark Dealer. **fuel_type**: Diesel, Petrol. "
                "**transmission_type**: Automatic, Manual. Ages 0–25, km 0–500,000, mileage 2–40 km/l, "
                "engine 600–8,000 cc, power 30–1,000 bhp, seats 2–10.")

st.markdown("**2. Upload your file**, or use the sample to try it out.")
up = st.file_uploader("CSV file", type="csv", key="batch_file")
if up is not None:
    try:
        df = pd.read_csv(up)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read the file as CSV: {e}")
        st.stop()
elif st.toggle("Use a sample of 12 historical listings from the dataset", value=True, key="batch_sample"):
    oof = ui.oof()
    df = oof[oof.model_listings >= C.MIN_LISTINGS].sample(12, random_state=7)[C.FEATURES + ["selling_price"]]
    df = df.rename(columns={"selling_price": "asking_price"}).reset_index(drop=True)
else:
    st.info("Upload a CSV, or switch on the sample.")
    st.stop()

if len(df) > 1000:
    st.error(f"The file has {len(df):,} rows; the limit is 1,000 per batch.")
    st.stop()
missing = [c for c in C.FEATURES if c not in df.columns]
if missing:
    st.error("Missing columns: " + ", ".join(missing) + ". Start from the template.")
    st.stop()

supported = {(r["brand"], r["model"]) for r in cat.to_dict("records")}
ok_idx, errors = [], []
for i, row in df.iterrows():
    try:
        rec = {c: row[c] for c in C.FEATURES}
        CarIn(**{k: (v.item() if hasattr(v, "item") else v) for k, v in rec.items()})
        if (rec["brand"], rec["model"]) not in supported:
            raise ValueError(f"unsupported model '{rec['brand']} {rec['model']}'")
        ok_idx.append(i)
    except (ValidationError, ValueError, TypeError) as e:
        msg = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()) \
            if isinstance(e, ValidationError) else str(e)
        errors.append({"row": i + 2, "problem": msg})

good = df.loc[ok_idx].reset_index(drop=True)
st.markdown(f"**3. Results.** {len(good)} of {len(df)} rows valued.")
if errors:
    st.warning(f"{len(errors)} rows could not be valued (row numbers count the header as row 1).")
    st.dataframe(pd.DataFrame(errors), hide_index=True, use_container_width=True)
if good.empty:
    st.stop()

pr = predict_with_range(to_frame(good[C.FEATURES].to_dict("records")), ui.artifact())
out = pd.concat([good, pr.round(0)], axis=1)
if "asking_price" in out.columns:
    ask = pd.to_numeric(out["asking_price"], errors="coerce")
    out["asking_vs_estimate_pct"] = (100 * (ask / out.predicted_price - 1)).round(1)
    out["verdict"] = [("" if pd.isna(a) else "above range" if a > h else "below range" if a < lo
                       else "within range") for a, lo, h in zip(ask, out.range_low, out.range_high, strict=False)]
c1, c2, c3 = st.columns(3)
ui.stat(c1, f"{len(out)}", "cars valued")
ui.stat(c2, ui.inr(out.predicted_price.sum()), "total estimated value")
if "verdict" in out.columns:
    ui.stat(c3, f"{(out.verdict == 'above range').sum()} / {(out.verdict == 'below range').sum()}",
            "above / below range")
view = out.assign(**{"Estimate": out.predicted_price.map(ui.inr),
                     "80% range": [f"{ui.inr(a)} to {ui.inr(b)}" for a, b in
                                   zip(out.range_low, out.range_high, strict=False)]})
show = ["brand", "model", "vehicle_age", "km_driven", "Estimate", "80% range"] + \
    [c for c in ["asking_vs_estimate_pct", "verdict"] if c in view.columns]
st.dataframe(view[show].rename(columns={
    "brand": "Brand", "model": "Model", "vehicle_age": "Age", "km_driven": "Km",
    "asking_vs_estimate_pct": "Asking vs estimate (%)", "verdict": "Verdict"}), hide_index=True,
    use_container_width=True, column_config={"Km": st.column_config.NumberColumn(format="%d")})
st.download_button("Download results (CSV)", out.to_csv(index=False), file_name="valuations.csv", mime="text/csv")
