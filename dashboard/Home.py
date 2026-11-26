"""Dashboard home page.  Run:  streamlit run dashboard/Home.py"""
import streamlit as st

from common import header, kpi_row, note, num, page_setup, pct, report

page_setup("Home")
header(
    "Intelligent phishing website detection using machine learning and MLOps",
    "PhishGuard ML",
    "Classifies a website as <b>phishing</b> or <b>legitimate</b> from 30 security indicators, "
    "explains every decision with SHAP, and runs on an MLOps pipeline with versioned models, "
    "experiment tracking, drift monitoring and validated retraining.",
)

evaluation = report("evaluation.json")
quality = report("data_quality.json")

if evaluation:
    m = evaluation["test"]["metrics"]
    st.subheader("Selected model on the untouched test set")
    st.caption(f"{evaluation['selected_model']['display_name']} · version {evaluation['model_version']} · "
               f"chosen by {evaluation['selection_rule']}; probabilities calibrated "
               f"({evaluation['calibration']}).")
    kpi_row([
        ("F1-score (phishing)", num(m["f1"]), "balance of precision and recall"),
        ("Recall", pct(m["recall"]), "phishing sites caught"),
        ("Precision", pct(m["precision"]), "flagged sites that are phishing"),
        ("False-positive rate", pct(m["false_positive_rate"]), "legitimate sites flagged"),
        ("ROC-AUC", num(m["roc_auc"]), "ranking quality"),
    ])
else:
    st.info("No trained model yet. Train one with `python main.py`, then refresh.", icon="ℹ️")

st.write("")
left, right = st.columns([1.15, 1])
with left:
    st.subheader("Dataset")
    if quality:
        c = quality["cleaning"]
        st.markdown(
            f"**UCI Phishing Websites** (Mohammad, Thabtah & McCluskey, CC BY 4.0): "
            f"{c['raw_rows']:,} labelled websites, 30 indicators coded -1 (phishing sign), "
            "0 (suspicious) or 1 (legitimate sign).")
        kpi_row([
            ("Raw rows", f"{c['raw_rows']:,}", "as downloaded"),
            ("Duplicates removed", f"{c['exact_duplicate_rows_removed']:,}", "exact copies"),
        ])
        st.write("")
        kpi_row([
            ("Conflicting rows removed", f"{c['conflicting_rows_removed']}",
             f"{c['conflicting_feature_vectors']} vectors with both labels"),
            ("Clean unique rows", f"{c['clean_rows']:,}", "used for modelling"),
        ])
        sizes = quality["split_sizes"]
        st.caption(f"Stratified split (seed {quality['seed']}): train {sizes['train']:,} · "
                   f"validation {sizes['validation']:,} · test {sizes['test']:,}. "
                   "No website appears in more than one split.")
    else:
        st.info("Run `python -m networksecurity.pipeline.data_pipeline` for the data report.")

with right:
    st.subheader("Explore")
    for title, text in [
        ("🔎 Detect", "Enter the 30 indicators, get a calibrated phishing probability and the "
                     "features that drove the decision."),
        ("📈 Performance", "Cross-validated model comparison, test metrics, ROC/PR curves, "
                          "confusion matrix, calibration."),
        ("🧠 Explainability", "Global SHAP importance and how each indicator pushes predictions."),
        ("📡 Monitoring", "Prediction log and data-drift checks (PSI, chi-square) against training data."),
        ("🧪 Experiments", "MLflow runs, hyperparameters, model versions and the approval audit trail."),
    ]:
        st.markdown(f'<div class="card" style="margin-bottom:.5rem"><h4>{title}</h4><p>{text}</p></div>',
                    unsafe_allow_html=True)

st.subheader("How the system works")
steps = [("1 · Validate", "schema, codes, labels"), ("2 · Clean", "duplicates & conflicts"),
         ("3 · Split", "60/20/20 stratified"), ("4 · Tune", "5-fold CV, 5 models"),
         ("5 · Calibrate", "validation split"), ("6 · Test once", "untouched test split"),
         ("7 · Gate", "approve, then promote"), ("8 · Serve & monitor", "API, SHAP, drift")]
for col, (title, text) in zip(st.columns(len(steps)), steps):
    col.markdown(f'<div class="step"><b>{title}</b><br><span>{text}</span></div>',
                 unsafe_allow_html=True)

st.write("")
note("<b>Input scope.</b> The model needs the 30 indicator values, several of which come from WHOIS "
     "records, traffic rankings and the page's HTML. It does <b>not</b> analyse a raw URL on its own; "
     "a URL-only system would need its own validated feature-extraction pipeline.")
