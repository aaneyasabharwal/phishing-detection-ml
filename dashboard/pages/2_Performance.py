"""Model performance: CV comparison, final test metrics and curves."""
import altair as alt
import pandas as pd
import streamlit as st

from common import (
    INK,
    LEGITIMATE,
    MUTED,
    PHISHING,
    empty_state,
    header,
    kpi_row,
    note,
    num,
    page_setup,
    pct,
    report,
)

page_setup("Performance", "📈")
header("Model performance", "How well does it work?",
       "Five algorithms were tuned with 5-fold cross-validation on the training split. The best "
       "was selected on those CV scores alone, calibrated on the validation split and evaluated "
       "once on the untouched test split.")

evaluation = report("evaluation.json")
comparison = report("model_comparison.json")
if not evaluation or not comparison:
    empty_state("Model reports", "python main.py")
    st.stop()

test = evaluation["test"]["metrics"]
st.subheader(f"Final model: {evaluation['selected_model']['display_name']} "
             f"(version {evaluation['model_version']})")
kpi_row([
    ("Accuracy", pct(test["accuracy"]), f"{test['n']:,} test websites"),
    ("Precision", pct(test["precision"]), "flagged that are phishing"),
    ("Recall", pct(test["recall"]), "phishing caught"),
    ("F1-score", num(test["f1"]), "phishing class"),
    ("ROC-AUC", num(test["roc_auc"]), "ranking"),
    ("PR-AUC", num(test["pr_auc"]), "average precision"),
    ("False positives", pct(test["false_positive_rate"]), "of legitimate flagged"),
])

# ------------------------------------------------------------------ comparison
st.subheader("Model comparison (cross-validation on the training split)")
table = pd.DataFrame(comparison)
show = table[["model", "cv_f1_mean", "cv_f1_std", "cv_recall_mean", "cv_precision_mean",
              "cv_fpr_mean", "cv_roc_auc_mean", "cv_pr_auc_mean", "train_f1_mean", "overfit_gap_f1",
              "search_seconds", "inference_ms_per_1000_rows"]].rename(columns={
    "cv_f1_mean": "F1", "cv_f1_std": "F1 std", "cv_recall_mean": "Recall",
    "cv_precision_mean": "Precision", "cv_fpr_mean": "FPR", "cv_roc_auc_mean": "ROC-AUC",
    "cv_pr_auc_mean": "PR-AUC", "train_f1_mean": "Train F1", "overfit_gap_f1": "Train-CV gap",
    "search_seconds": "Tuning (s)", "inference_ms_per_1000_rows": "ms / 1000 rows"})
st.dataframe(show.style.format(precision=4).highlight_max(subset=["F1", "ROC-AUC"], color="#1c3a63"),
             hide_index=True, use_container_width=True)

chart_df = table[table["eligible"]].sort_values("cv_f1_mean", ascending=False).copy()
order = list(chart_df["model"])
lo = float((chart_df["cv_f1_mean"] - chart_df["cv_f1_std"]).min()) - 0.003
hi = float((chart_df["cv_f1_mean"] + chart_df["cv_f1_std"]).max()) + 0.003
points = alt.Chart(chart_df).mark_point(filled=True, size=90, color=LEGITIMATE).encode(
    x=alt.X("cv_f1_mean:Q", title="Mean CV F1 (phishing) ± 1 std",
            scale=alt.Scale(domain=[lo, hi], zero=False)),
    y=alt.Y("model:N", sort=order, title=None),
    tooltip=[alt.Tooltip("model:N"), alt.Tooltip("cv_f1_mean:Q", format=".4f", title="F1"),
             alt.Tooltip("cv_f1_std:Q", format=".4f", title="std"),
             alt.Tooltip("cv_roc_auc_mean:Q", format=".4f", title="ROC-AUC")])
bars = alt.Chart(chart_df).transform_calculate(
    lo="datum.cv_f1_mean - datum.cv_f1_std", hi="datum.cv_f1_mean + datum.cv_f1_std"
).mark_rule(color=LEGITIMATE, strokeWidth=2).encode(x="lo:Q", x2="hi:Q", y=alt.Y("model:N", sort=order))
st.altair_chart((bars + points).properties(height=230), use_container_width=True, theme=None)
best = chart_df.iloc[0]
runner = chart_df.iloc[1]
note(f"<b>{best['model']}</b> has the highest mean CV F1 ({best['cv_f1_mean']:.4f} ± "
     f"{best['cv_f1_std']:.4f}). {runner['model']} is close ({runner['cv_f1_mean']:.4f} ± "
     f"{runner['cv_f1_std']:.4f}); the difference is within one standard deviation, so both are "
     "strong choices. The no-skill baseline scores "
     f"{table[~table['eligible']]['cv_f1_mean'].iloc[0]:.3f} F1 / 0.5 ROC-AUC.")


def curve_chart(curves: dict, kind: str, title: str):
    rows = []
    for name, c in curves.items():
        xs, ys = (c["roc"]["fpr"], c["roc"]["tpr"]) if kind == "roc" else (c["pr"]["recall"], c["pr"]["precision"])
        score = c.get("roc_auc" if kind == "roc" else "pr_auc")
        rows += [{"model": f"{name} ({score:.3f})", "x": x, "y": y} for x, y in zip(xs, ys)]
    df = pd.DataFrame(rows)
    x_title = "False-positive rate" if kind == "roc" else "Recall"
    y_title = "True-positive rate (recall)" if kind == "roc" else "Precision"
    chart = alt.Chart(df).mark_line(interpolate="step-after" if kind == "pr" else "linear").encode(
        x=alt.X("x:Q", title=x_title, scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("model:N", title="Model (AUC)"),
        tooltip=["model:N", alt.Tooltip("x:Q", format=".3f", title=x_title),
                 alt.Tooltip("y:Q", format=".3f", title=y_title)])
    if kind == "roc":
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
            color=MUTED, strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
        chart = diag + chart
    return chart.properties(title=title, height=330)


st.subheader("Curves")
which = st.radio("Show", ["Final model on the test split", "All tuned candidates on the validation split"],
                 horizontal=True)
if which.startswith("Final"):
    name = evaluation["selected_model"]["display_name"]
    curves = {name: {**evaluation["test"]["curves"], "roc_auc": test["roc_auc"], "pr_auc": test["pr_auc"]}}
else:
    curves = evaluation["candidate_validation_curves"]
c1, c2 = st.columns(2)
c1.altair_chart(curve_chart(curves, "roc", "ROC curve"), use_container_width=True, theme=None)
c2.altair_chart(curve_chart(curves, "pr", "Precision-recall curve"), use_container_width=True, theme=None)

# ------------------------------------------------------------------ confusion & calibration
c1, c2 = st.columns(2)
with c1:
    cm = test["confusion_matrix"]
    cells = pd.DataFrame([
        {"actual": "Phishing", "predicted": "Phishing", "n": cm["tp"], "kind": "True positive"},
        {"actual": "Phishing", "predicted": "Legitimate", "n": cm["fn"], "kind": "False negative"},
        {"actual": "Legitimate", "predicted": "Phishing", "n": cm["fp"], "kind": "False positive"},
        {"actual": "Legitimate", "predicted": "Legitimate", "n": cm["tn"], "kind": "True negative"}])
    cells["share"] = cells["n"] / cells.groupby("actual")["n"].transform("sum")
    base = alt.Chart(cells).encode(x=alt.X("predicted:N", title="Predicted", sort=["Phishing", "Legitimate"]),
                                   y=alt.Y("actual:N", title="Actual", sort=["Phishing", "Legitimate"]))
    heat = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color("share:Q", scale=alt.Scale(range=["#16233a", "#3987e5"], domain=[0, 1]), legend=None),
        tooltip=["kind:N", "n:Q", alt.Tooltip("share:Q", format=".1%")])
    text = base.mark_text(fontSize=15, color=INK).encode(text=alt.Text("n:Q"))
    label = base.mark_text(fontSize=10, dy=18, color="#c3cede").encode(text="kind:N")
    st.altair_chart((heat + text + label).properties(title="Confusion matrix (test split)", height=300),
                    use_container_width=True, theme=None)
with c2:
    cal = evaluation["test"]["curves"]["calibration"]
    cal_df = pd.DataFrame({"predicted": cal["mean_predicted"], "observed": cal["fraction_positive"]})
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
        color=MUTED, strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
    line = alt.Chart(cal_df).mark_line(point=True, color=PHISHING).encode(
        x=alt.X("predicted:Q", title="Predicted probability of phishing", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("observed:Q", title="Observed share phishing", scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("predicted:Q", format=".2f"), alt.Tooltip("observed:Q", format=".2f")])
    st.altair_chart((diag + line).properties(title="Calibration (test split)", height=300),
                    use_container_width=True, theme=None)
    unc = evaluation["test"]["uncalibrated_metrics"]
    st.caption(f"Brier score {unc['brier_score']:.4f} before calibration → {test['brier_score']:.4f} after "
               "(lower is better). Points on the dashed line mean the probabilities can be taken at face value.")

# ------------------------------------------------------------------ threshold
st.subheader("Decision threshold (validation split)")
thr = pd.DataFrame(evaluation["validation"]["threshold_table"])
long = thr.melt("threshold", ["recall", "precision", "false_positive_rate"], var_name="metric")
chart = alt.Chart(long).mark_line(point=True).encode(
    x=alt.X("threshold:Q", title="Threshold on calibrated probability"),
    y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("metric:N", title=None),
    tooltip=["threshold:Q", "metric:N", alt.Tooltip("value:Q", format=".3f")])
rule = alt.Chart(pd.DataFrame({"t": [evaluation["decision_threshold"]]})).mark_rule(
    color=INK, strokeDash=[4, 3]).encode(x="t:Q")
st.altair_chart((chart + rule).properties(height=280), use_container_width=True, theme=None)
st.caption("Lowering the threshold catches more phishing (higher recall) at the cost of flagging more "
           "legitimate sites. The threshold is fixed at 0.5 on calibrated probabilities; this chart "
           "shows the trade-off for an operator who wants a different balance.")

with st.expander("Classification report and acceptance gate"):
    st.code(evaluation["test"]["classification_report"])
    gate = pd.DataFrame(evaluation["gate"]["checks"])
    st.dataframe(gate, hide_index=True, use_container_width=True)
