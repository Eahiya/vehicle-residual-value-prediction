import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import ui
from vrv import config as C
from vrv import theme as T

ui.setup("Method and limits")
m, a = ui.metrics(), ui.analysis()
log = json.loads(C.REMOVAL_LOG.read_text())
sel, test, conf = m["selection"], m["test"], m["conformal"]
o = test["overall"]
NICE = {"median_baseline": "Median baseline", "ridge": "Ridge regression", "random_forest": "Random forest",
        "xgboost": "XGBoost (tuned)", "luxury_only": "luxury cars only", "all_cars": "all cars"}


def ci(d, fmt):
    return f"{fmt(d['value'])} ({fmt(d['ci95'][0])} to {fmt(d['ci95'][1])})"


st.header("Limits to keep in mind")
st.markdown(f"""
- **Asking prices, not sale prices.** The data are online CarDekho listings. Final sale prices may differ.
- **No collection date.** The file does not say when the listings were collected, so prices may be out of date.
- **One snapshot in time.** Value-by-age curves compare different cars at one time. They estimate how price
  differs by age; they are not a forecast for any particular car.
- **Small groups are hidden.** Results for models or brands with fewer than {C.MIN_LISTINGS} listings are not
  shown. Only {len(ui.catalogue())} models qualify.
- **Missing detail.** Trim, condition, service history, colour, city and options are not in the data. Land Rover's
  model column only says "Rover" (Range Rover vs Discovery is unknown).
- **Range coverage.** The first 80% range contained {conf['test_coverage']:.1%} of test asking prices
  (95% CI {conf['test_coverage_ci95'][0]:.0%} to {conf['test_coverage_ci95'][1]:.0%}), below its 80% target. A study on
  non-test listings found it too narrow for cheaper cars and too wide for mid-priced ones, so the range is now set
  separately for each third of price; it held for {m['range']['cv_coverage']:.1%} in cross-validation. It has not been
  re-checked on the test set, because that result is what prompted the change.
- **SHAP is not causation.** It explains how the model uses inputs, not what drives prices in the real world.
""")

st.header("Data")
st.markdown(f"""
Source: [CarDekho used car dataset]({C.SOURCE_URL}) by manishkr1754 on GitHub (no licence stated, so the raw file
is not redistributed here). {log['raw_rows']:,} raw rows; {log['steps'][1]['removed']} exact duplicates removed
before any split; {log['rule_removed_total']} rows broke written plausibility rules (for example over 100,000 km
per year, or 0 seats). That leaves **{log['luxury_rows']:,} luxury listings** across
{len(log['luxury_rows_by_brand'])} brands. Splits: {', '.join(f"{k} {v}" for k, v in m['data']['split_sizes'].items())}.
""")

st.header("Model choice")
rows = []
for k, v in m["validation_comparison"].items():
    name, ts = k.split("|")
    rows.append({"Model": NICE[name], "Trained on": NICE[ts], "MAE": ui.inr(v["mae_inr"]["value"]),
                 "MAE 95% CI": f"{ui.inr(v['mae_inr']['ci95'][0])} to {ui.inr(v['mae_inr']['ci95'][1])}",
                 "Median % error": f"{v['mdape_pct']['value']:.1f}%", "R²": f"{v['r2']['value']:.2f}"})
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
d = sel["xgboost_vs_best_simpler"]
st.markdown(f"""
Scored on {m['data']['split_sizes']['validation']} luxury validation cars. Tuned XGBoost cut MAE by
{d['relative_improvement_pct']:.1f}% versus {NICE[sel['best_simpler_model']]}, but the 95% interval of the
difference ({ui.inr(d['ci95'][0])} to {ui.inr(d['ci95'][1])}) includes zero, so it is **not clearly better**.
The app therefore uses the simpler **{NICE[sel['chosen_model']]}**, trained on **{NICE[sel['chosen_training_set']]}**.
Training on all cars made that model worse on luxury cars.
""" if not sel["xgboost_clearly_better"] else "XGBoost was clearly better and is used.")

st.header("Test results")
st.markdown(f"""
The test split ({o['n']} listings) was scored once, after every choice above was fixed.

- Mean absolute error: **{ci(o['mae_inr'], ui.inr)}**
- Median absolute percentage error: **{ci(o['mdape_pct'], lambda x: f'{x:.1f}%')}**
- R² (rupees): **{ci(o['r2'], lambda x: f'{x:.2f}')}**
- First 80% range: contained **{conf['test_coverage']:.1%}** of asking prices; typical width {ui.inr(conf['test_median_range_width_inr'])}
- Current 80% range (set by price band, see Model performance): **{m['range']['cv_coverage']:.1%}** in cross-validation on
  {m['range']['rows_used']} non-test listings; typical width {ui.inr(m['range']['cv_median_width_inr'])}. Not re-measured on test.
""")
br = [{"Brand": b, "Test listings": v["n"],
       "MAE": ui.inr(v["mae_inr"]["value"]) if not v["suppressed"] else "hidden (under 20)",
       "MAE 95% CI": (f"{ui.inr(v['mae_inr']['ci95'][0])} to {ui.inr(v['mae_inr']['ci95'][1])}"
                      if not v["suppressed"] else ""),
       "Median % error": f"{v['mdape_pct']['value']:.1f}%" if not v["suppressed"] else ""}
      for b, v in test["by_brand"].items()]
st.dataframe(pd.DataFrame(br), hide_index=True, use_container_width=True)

st.header("What the model relies on")
imp = pd.Series(m["shap_global_mean_abs_log"]).sort_values()
fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker=dict(color=T.ACCENT, cornerradius=4),
                       hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
fig.update_xaxes(title="Mean |SHAP| on the log-price scale")
T.style(fig, f"Age matters most to the model, followed by {imp.index[-2].replace('_', ' ')}", height=380)
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
ui.note("Mean absolute SHAP value across all luxury listings. This describes the model, not cause and effect.")

st.header("Market findings")
for f in sorted((C.FIGURES).glob("*.png")):
    st.image(str(f), use_container_width=True)
ui.note("Charts come from scripts/analysis.py; interactive versions are in reports/figures/*.html.")
