import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import ui
from vrv import config as C
from vrv import theme as T

ui.setup("Model performance", caveat=False)
m = ui.metrics()
t = pd.read_csv(C.REPORTS / "test_predictions.csv")
o, conf, sel = m["test"]["overall"], m["conformal"], m["selection"]
NICE = {"median_baseline": "Median baseline", "ridge": "Ridge", "random_forest": "Random forest",
        "xgboost": "XGBoost (tuned)", "luxury_only": "luxury only", "all_cars": "all cars"}
TRAINED = {"luxury_only": "luxury cars only", "all_cars": "all cars"}
ui.lede(f"Results for the model in use ({NICE[sel['chosen_model']]}, trained on "
        f"{TRAINED[sel['chosen_training_set']]}) on {o['n']} held-out test listings. The test set was scored "
        "once, after every modelling choice was fixed.")

k = st.columns(4)
ui.stat(k[0], ui.inr(o["mae_inr"]["value"]), f"average error (95% CI {ui.inr(o['mae_inr']['ci95'][0])}–"
                                             f"{ui.inr(o['mae_inr']['ci95'][1])})")
ui.stat(k[1], f"{o['mdape_pct']['value']:.1f}%", f"median % error (CI {o['mdape_pct']['ci95'][0]:.1f}–"
                                                 f"{o['mdape_pct']['ci95'][1]:.1f}%)")
ui.stat(k[2], f"{o['r2']['value']:.2f}", f"R² (CI {o['r2']['ci95'][0]:.2f}–{o['r2']['ci95'][1]:.2f})")
ui.stat(k[3], f"{conf['test_coverage']:.1%}", f"inside the first 80% range (CI {conf['test_coverage_ci95'][0]:.0%}–"
                                             f"{conf['test_coverage_ci95'][1]:.0%}); see Range coverage")

tab1, tab2, tab3, tab4 = st.tabs(["Predicted vs actual", "Errors by brand", "Range coverage", "Model comparison"])

with tab1:
    lo, hi = t[[C.TARGET, "predicted_price"]].min().min() / 1e5 * 0.8, t[[C.TARGET, "predicted_price"]].max().max() / 1e5 * 1.2
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=T.MUTED, dash="dot", width=1),
                             hoverinfo="skip", name="Perfect prediction"))
    fig.add_trace(go.Scatter(
        x=t.predicted_price / 1e5, y=t[C.TARGET] / 1e5, mode="markers", name="Test listing",
        marker=dict(color=[T.ACCENT if c else T.CONTEXT for c in t.covered], size=8,
                    line=dict(color=T.SURFACE, width=1)),
        customdata=[[f"{b} {mo}", a, ui.inr(p), ui.inr(y)] for b, mo, a, p, y in
                    zip(t.brand, t.model, t.vehicle_age, t.predicted_price, t[C.TARGET], strict=False)],
        hovertemplate="%{customdata[0]}, %{customdata[1]} yrs<br>Estimate %{customdata[2]}"
                      "<br>Asking %{customdata[3]}<extra></extra>"))
    fig.update_xaxes(type="log", title="Model estimate (₹ lakh, log scale)", **ui.LAKH_TICKS)
    fig.update_yaxes(type="log", title="Actual asking price (₹ lakh, log scale)", **ui.LAKH_TICKS)
    T.style(fig, f"Gold points fall inside their 80% range ({int(t.covered.sum())} of {len(t)}); grey fall outside",
            520)
    fig.update_layout(showlegend=False)
    ui.plot(fig)
    err = 100 * (t.predicted_price / t[C.TARGET] - 1)
    fig = go.Figure(go.Histogram(x=err, xbins=dict(size=5), marker=dict(color=T.ACCENT, line=dict(
        color=T.SURFACE, width=1)), hovertemplate="%{x}: %{y} listings<extra></extra>"))
    fig.update_xaxes(title="Estimate vs actual asking price (%)", ticksuffix="%")
    fig.update_yaxes(title="Listings")
    T.style(fig, f"Half the estimates are within {o['mdape_pct']['value']:.0f}% of the asking price", 300)
    ui.plot(fig)

with tab2:
    rows = [{"brand": b, **v} for b, v in m["test"]["by_brand"].items()]
    shown = [r for r in rows if not r["suppressed"]]
    fig = go.Figure(go.Bar(
        y=[f"{r['brand']} (n={r['n']})" for r in shown], x=[r["mdape_pct"]["value"] for r in shown],
        orientation="h", marker=dict(color=T.ACCENT, cornerradius=4),
        error_x=dict(type="data", symmetric=False,
                     array=[r["mdape_pct"]["ci95"][1] - r["mdape_pct"]["value"] for r in shown],
                     arrayminus=[r["mdape_pct"]["value"] - r["mdape_pct"]["ci95"][0] for r in shown],
                     color=T.MUTED, thickness=2, width=6),
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.update_xaxes(title="Median absolute % error on test listings", ticksuffix="%", rangemode="tozero")
    T.style(fig, "Errors by brand overlap; the test set is too small to rank brands", 300)
    ui.plot(fig)
    st.dataframe(pd.DataFrame([{
        "Brand": r["brand"], "Test listings": r["n"],
        "Average error": "hidden (under 20)" if r["suppressed"] else ui.inr(r["mae_inr"]["value"]),
        "Median % error": "" if r["suppressed"] else f"{r['mdape_pct']['value']:.1f}%",
        "Inside 80% range": "" if r["suppressed"] else
        f"{conf['test_coverage_by_brand'][r['brand']]['coverage']:.0%}"} for r in rows]),
        hide_index=True, use_container_width=True)

with tab3:
    t["band"] = pd.qcut(t.predicted_price, 4, labels=["Lowest quarter", "Second", "Third", "Highest quarter"])
    g = t.groupby("band", observed=True).agg(n=("covered", "size"), cov=("covered", "mean"),
                                             lo=("predicted_price", "min"), hi=("predicted_price", "max"))
    fig = go.Figure(go.Bar(
        x=[f"{b}<br>{ui.inr(r.lo)}–{ui.inr(r.hi)}<br>n={r.n}" for b, r in g.iterrows()], y=100 * g["cov"],
        marker=dict(color=T.ACCENT, cornerradius=4), hovertemplate="%{y:.0f}% inside<extra></extra>"))
    fig.add_hline(y=80, line=dict(color=T.MUTED, dash="dot"), annotation_text="80% target",
                  annotation_font_color=T.MUTED)
    fig.update_yaxes(title="Test listings inside their 80% range", ticksuffix="%", range=[0, 100])
    T.style(fig, "Share of test listings inside the 80% range, by estimated price", 380)
    ui.plot(fig)
    ui.note(f"Overall {conf['test_coverage']:.1%} of test listings fell inside the range (95% CI "
            f"{conf['test_coverage_ci95'][0]:.0%}–{conf['test_coverage_ci95'][1]:.0%}), below the 80% target. "
            f"With about {int(g.n.min())} listings per band, differences between bands are within noise. "
            "This is the first range, set on a separate calibration split before the test set was scored.")

    r = m["range"]
    st.subheader("Why the range changed")
    st.markdown(
        f"The shortfall prompted a study on the {r['rows_used']} **non-test** listings (5 × repeated grouped 5-fold "
        "cross-validation, decision rule fixed before running). The first method was not biased overall "
        f"({r['original_method_cv_coverage']:.1%}), but it was too narrow for cheaper cars and too wide for mid-priced "
        "ones. The range is now set separately for each third of estimated price, from about five times more "
        f"residuals: {r['cv_coverage']:.1%} overall, and narrower (typical width {ui.inr(r['cv_median_width_inr'])} "
        f"instead of {ui.inr(r['original_method_cv_median_width_inr'])}).")
    bands = list(r["cv_coverage_by_price_band"])
    fig = go.Figure()
    fig.add_trace(go.Bar(name="First range", x=bands, y=[100 * r["original_method_cv_coverage_by_price_band"][b]
                                                       for b in bands],
                         marker=dict(color=T.CONTEXT, cornerradius=4),
                         hovertemplate="First range, %{x}: %{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Bar(name="Current range (by price band)", x=bands,
                         y=[100 * r["cv_coverage_by_price_band"][b] for b in bands],
                         marker=dict(color=T.ACCENT, cornerradius=4),
                         hovertemplate="Current range, %{x}: %{y:.1f}%<extra></extra>"))
    fig.add_hline(y=80, line=dict(color=T.MUTED, dash="dot"), annotation_text="80% target",
                  annotation_font_color=T.MUTED)
    fig.update_yaxes(title="Listings inside their 80% range", ticksuffix="%", range=[60, 95])
    fig.update_xaxes(title="Estimated price band (thirds of non-test listings)")
    T.style(fig, "Cross-validated coverage by price band, non-test listings only", 340)
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08,
                      legend=dict(orientation="h", y=1.12, x=0))
    ui.plot(fig)
    ui.note("The current range has not been re-checked on the test set: the test result prompted the change, so a "
            "second look at those same listings would not be an independent check. The point estimates did not "
            "change, so the test errors above still apply.")

with tab4:
    rows = []
    for key, v in m["validation_comparison"].items():
        name, ts = key.split("|")
        rows.append({"label": f"{NICE[name]}, {NICE[ts]}", "mae": v["mae_inr"]["value"],
                     "lo": v["mae_inr"]["ci95"][0], "hi": v["mae_inr"]["ci95"][1],
                     "chosen": name == sel["chosen_model"] and ts == sel["chosen_training_set"]})
    d = pd.DataFrame(rows).sort_values("mae", ascending=False)
    fig = go.Figure(go.Scatter(
        x=d.mae / 1e5, y=d.label, mode="markers",
        marker=dict(color=[T.ACCENT if c else T.CONTEXT for c in d.chosen], size=12,
                    line=dict(color=T.SURFACE, width=2)),
        error_x=dict(type="data", symmetric=False, array=(d.hi - d.mae) / 1e5, arrayminus=(d.mae - d.lo) / 1e5,
                     color=T.MUTED, thickness=2, width=0),
        hovertemplate="%{y}: ₹%{x:.2f} lakh<extra></extra>"))
    fig.update_xaxes(title="Average error on luxury validation cars (₹ lakh, 95% CI)", rangemode="tozero")
    T.style(fig, "Gold is the model in use. XGBoost's lead over Ridge is within the uncertainty", 420)
    ui.plot(fig)
    dd = sel["xgboost_vs_best_simpler"]
    ui.note(f"Selection rule, fixed before seeing results: {sel['rule']} XGBoost improved validation error by "
            f"{dd['relative_improvement_pct']:.1f}%, but the 95% interval of the difference "
            f"({ui.inr(dd['ci95'][0])} to {ui.inr(dd['ci95'][1])}) includes zero.")
    st.markdown("**What the model relies on overall** (mean |SHAP| on the log-price scale)")
    imp = pd.Series(m["shap_global_mean_abs_log"]).sort_values()
    fig = go.Figure(go.Bar(x=imp.values, y=[ui.NAMES.get(i, i) for i in imp.index], orientation="h",
                           marker=dict(color=T.ACCENT, cornerradius=4), hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    T.style(fig, height=360)
    ui.plot(fig)
    ui.note("SHAP describes how the model uses inputs; it does not prove cause and effect.")
