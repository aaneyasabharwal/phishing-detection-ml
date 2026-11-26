"""Data monitoring: prediction log, reference statistics and drift checks."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import (
    INK,
    SETTINGS,
    STATUS,
    STATUS_ICON,
    empty_state,
    header,
    kpi_row,
    load_json,
    note,
    page_setup,
    pct,
    registry,
)
from networksecurity.components.data_validation import DataSchema, validate_dataframe
from networksecurity.config import load_params
from networksecurity.monitoring.drift import (
    DriftThresholds,
    detect_drift,
    load_history,
    save_drift_report,
)
from networksecurity.monitoring.prediction_log import PredictionLogger

page_setup("Monitoring", "📡")
header("Data monitoring", "Is the incoming data still like the training data?",
       "Drift is measured per indicator against the training split with the Population Stability "
       "Index (size of the shift) and a chi-square test (statistical significance).")

reg = registry()
if not reg or not reg.get("champion"):
    empty_state("A champion model", "python main.py")
    st.stop()

champion = reg["champion"]
reference = load_json(str(SETTINGS.model_store_dir / "versions" / champion / "reference_profile.json"))
schema = DataSchema.load(SETTINGS.schema_path)
thresholds = DriftThresholds.from_params(load_params(SETTINGS.params_path))
log = PredictionLogger(SETTINGS.monitoring_dir)
summary = log.summary()

kpi_row([
    ("Reference rows", f"{reference['n_rows']:,}", f"training split of {champion}"),
    ("Predictions logged", f"{summary['count']:,}", "API requests (all channels)"),
    ("Predicted phishing", pct(summary.get("phishing_share")) if summary["count"] else "–",
     f"training share {pct(reference.get('phishing_share'))}"),
    ("PSI thresholds", f"{thresholds.psi_warning} / {thresholds.psi_alert}", "warning / alert"),
])

# ------------------------------------------------------------------ run a check
st.subheader("Run a drift check")
source = st.radio("Current data", ["Logged API predictions (real)", "Upload a CSV",
                                   "Simulated drift (demonstration only)"], horizontal=True)
current, label = None, None
if source.startswith("Logged"):
    if summary["count"]:
        current, label = log.features_frame(), "logged predictions"
    else:
        st.info("No predictions logged yet. Make some on the Detect page or via the API.")
elif source.startswith("Upload"):
    upload = st.file_uploader("CSV with the 30 indicator columns", type=["csv"])
    if upload is not None:
        df = pd.read_csv(upload)
        report_ = validate_dataframe(df, schema, require_target=False)
        if report_.is_valid:
            current, label = df, f"upload: {upload.name}"
        else:
            st.error(report_.summary())
else:
    st.warning("SIMULATED DATA. This creates an artificial batch by re-sampling the training "
               "distribution and then forcing a share of sites to show phishing signs on the selected "
               "indicators. It demonstrates the detector; it is not real monitoring data.", icon="⚠️")
    feats = st.multiselect("Indicators to shift", list(schema.feature_columns),
                           default=["SSLfinal_State", "URL_of_Anchor", "web_traffic"])
    strength = st.slider("Share of rows shifted", 0.0, 1.0, 0.5, 0.05)
    n = st.slider("Batch size", 50, 2000, 500, 50)
    rng = np.random.default_rng(7)
    def _probs(f):
        p = np.asarray(reference["features"][f]["proportions"], float)
        return p / p.sum()  # stored proportions are rounded; renormalise exactly

    sim = pd.DataFrame({f: rng.choice(reference["features"][f]["categories"], size=n, p=_probs(f))
                        for f in schema.feature_columns})
    for f in feats:
        mask = rng.random(n) < strength
        sim.loc[mask, f] = min(schema.allowed_values[f])
    current, label = sim, f"SIMULATED ({', '.join(feats) or 'no shift'}, {strength:.0%})"

if current is not None and st.button("Run drift check", type="primary"):
    result = detect_drift(reference, current, schema, thresholds, current_label=label)
    save_drift_report(result, SETTINGS.monitoring_dir)
    st.session_state["drift_result"] = result
    load_json.clear()

result = st.session_state.get("drift_result") or load_json(
    str(SETTINGS.monitoring_dir / "drift_report_latest.json"))

if result:
    s = result["summary"]
    level = "alert" if s["dataset_drift"] else ("warning" if s["features_warning"] or s["features_alert"] else "ok")
    headline = {"alert": "Dataset drift detected", "warning": "Some indicators shifted",
                "ok": "No significant drift"}[level]
    st.markdown(f'<div class="verdict" style="border-color:{STATUS[level]};background:rgba(0,0,0,.15)">'
                f'<div class="title" style="color:{STATUS[level]}">{STATUS_ICON[level]} {headline}</div>'
                f'<div class="detail">{result["current_label"]} · {result["current_rows"]:,} rows · '
                f'{s["features_alert"]} alert, {s["features_warning"]} warning, {s["features_ok"]} ok · '
                f'max PSI {s["max_psi"]:.3f} · {result["generated_at"][:19]} UTC</div></div>',
                unsafe_allow_html=True)
    if not result["reliable"]:
        st.warning(f"Only {result['current_rows']} rows: fewer than {thresholds.min_samples}, so this "
                   "result is not reliable and no dataset-level alert is raised.")
    rows = [{"feature": f, "psi": v["psi"], "p_value": v["chi2_p_value"],
             "significant": v["significant"], "status": v["status"]}
            for f, v in result["features"].items()]
    df = pd.DataFrame(rows).sort_values("psi", ascending=False)
    df["status label"] = df["status"].map(lambda x: f"{STATUS_ICON[x]} {x}")
    bars = alt.Chart(df.head(15)).mark_bar(height=13).encode(
        x=alt.X("psi:Q", title="Population Stability Index"),
        y=alt.Y("feature:N", sort="-x", title=None),
        color=alt.Color("status label:N", title="Status",
                        scale=alt.Scale(domain=[f"{STATUS_ICON[k]} {k}" for k in STATUS],
                                        range=list(STATUS.values()))),
        tooltip=["feature:N", alt.Tooltip("psi:Q", format=".4f"), alt.Tooltip("p_value:Q", format=".2e"),
                 "significant:N", "status:N"])
    rules = alt.Chart(pd.DataFrame({"t": [thresholds.psi_warning, thresholds.psi_alert]})).mark_rule(
        color=INK, strokeDash=[4, 3]).encode(x="t:Q")
    c1, c2 = st.columns([1.2, 1])
    c1.altair_chart((bars + rules).properties(title="Top 15 indicators by PSI", height=380),
                    use_container_width=True, theme=None)
    with c2:
        feature = st.selectbox("Compare distributions", list(df["feature"]))
        f = result["features"][feature]
        comp = pd.DataFrame([{"code": k, "share": v, "data": "reference (training)"}
                             for k, v in f["reference_proportions"].items()] +
                            [{"code": k, "share": v, "data": "current"}
                             for k, v in f["current_proportions"].items()])
        st.altair_chart(alt.Chart(comp).mark_bar().encode(
            x=alt.X("code:N", title=f"{feature} code", axis=alt.Axis(labelAngle=0)), xOffset="data:N",
            y=alt.Y("share:Q", axis=alt.Axis(format=".0%", labelPadding=4), title="Share of rows"),
            color=alt.Color("data:N", title=None),
            tooltip=["data:N", "code:N", alt.Tooltip("share:Q", format=".1%")]).properties(
                height=330, padding={"left": 12, "top": 4, "right": 4, "bottom": 4}),
            use_container_width=True, theme=None)
    with st.expander("All indicators"):
        st.dataframe(df.drop(columns=["status label"]), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ history
st.subheader("Monitoring history")
history = load_history(SETTINGS.monitoring_dir)
if history:
    hist = pd.DataFrame(history)
    hist["time"] = pd.to_datetime(hist["generated_at"])
    st.altair_chart(alt.Chart(hist).mark_line(point=True).encode(
        x=alt.X("time:T", title=None), y=alt.Y("max_psi:Q", title="Max PSI"),
        tooltip=["current_label:N", "current_rows:Q", alt.Tooltip("max_psi:Q", format=".3f"),
                 "features_alert:Q", "dataset_drift:N"]).properties(height=220),
        use_container_width=True, theme=None)
    st.dataframe(hist[["generated_at", "current_label", "current_rows", "reliable", "features_alert",
                       "features_warning", "max_psi", "dataset_drift"]].iloc[::-1],
                 hide_index=True, use_container_width=True)
else:
    st.caption("No drift checks recorded yet.")

if summary["count"]:
    st.subheader("Prediction log")
    records = pd.DataFrame([{k: r[k] for k in ("timestamp", "model_version", "channel", "prediction",
                                                "phishing_probability")} for r in log.read(limit=500)])
    st.dataframe(records.iloc[::-1], hide_index=True, use_container_width=True)
note("Stored per prediction: time, random request id, model version, the 30 indicator codes, the "
     "prediction and its probability. No IP addresses, URLs or other personal data are recorded.")
