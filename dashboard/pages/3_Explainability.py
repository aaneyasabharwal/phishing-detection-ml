"""Explainable AI: global SHAP importance and the SHAP summary (beeswarm)."""
import altair as alt
import pandas as pd
import streamlit as st

from common import LEGITIMATE, PHISHING, SERIES, SUSPICIOUS, empty_state, header, note, page_setup, report
from networksecurity.serving.schemas import FEATURE_DESCRIPTIONS

page_setup("Explainability", "🧠")
header("Explainable AI", "Why does the model decide what it decides?",
       "SHAP splits every prediction into one contribution per indicator: base value + "
       "contributions = model output. Positive values push towards phishing, negative towards legitimate.")

shap_global = report("shap_global.json")
shap_values = report("shap_values.json")
if not shap_global:
    empty_state("SHAP reports", "python main.py")
    st.stop()

units = shap_global["output_units"]
st.caption(f"Model explained: **{shap_global['model']}** (the selected model) using the "
           f"**{shap_global['method']}** SHAP explainer, on {shap_global['n_rows']} websites from the "
           f"{shap_global['rows_source']}. Units: {units}.")

top_n = st.slider("Indicators to show", 5, 30, 15)
importance = pd.DataFrame(shap_global["feature_importance"]).head(top_n)
importance["description"] = importance["feature"].map(FEATURE_DESCRIPTIONS)
importance["average direction"] = importance["mean_shap"].apply(
    lambda v: "towards phishing" if v > 0 else "towards legitimate")

left, right = st.columns([1, 1.25])
with left:
    chart = alt.Chart(importance).mark_bar(color=SERIES[0], height=14).encode(
        x=alt.X("mean_abs_shap:Q", title=f"Mean |SHAP| ({units})"),
        y=alt.Y("feature:N", sort="-x", title=None),
        tooltip=["feature:N", "description:N", alt.Tooltip("mean_abs_shap:Q", format=".4f")])
    st.altair_chart(chart.properties(title="Global feature importance", height=26 * len(importance) + 40),
                    use_container_width=True, theme=None)

with right:
    if shap_values:
        rows = []
        for feature in importance["feature"]:
            v = shap_values["values"][feature]
            rows += [{"feature": feature, "shap": s, "code": c} for s, c in zip(v["shap"], v["code"])]
        df = pd.DataFrame(rows)
        df["code meaning"] = df["code"].map({-1: "-1 phishing sign", 0: "0 suspicious",
                                             1: "1 legitimate sign"})
        swarm = alt.Chart(df).transform_calculate(jitter="(random() - 0.5) * 0.7").mark_circle(
            size=14, opacity=0.6).encode(
            x=alt.X("shap:Q", title=f"SHAP value ({units})  ←legitimate · phishing→"),
            y=alt.Y("feature:N", sort=list(importance["feature"]), title=None),
            yOffset=alt.YOffset("jitter:Q"),
            color=alt.Color("code meaning:N", title="Indicator code",
                            scale=alt.Scale(domain=["-1 phishing sign", "0 suspicious", "1 legitimate sign"],
                                            range=[PHISHING, SUSPICIOUS, LEGITIMATE])),
            tooltip=["feature:N", "code meaning:N", alt.Tooltip("shap:Q", format="+.4f")])
        st.altair_chart(swarm.properties(title="SHAP summary: one dot per website",
                                         height=26 * len(importance) + 40),
                        use_container_width=True, theme=None)

top = importance.iloc[0]
note(f"<b>How to read this.</b> {top['feature']} ({top['description'].lower()}) has the largest average "
     "impact. In the summary, red dots (code -1, the rule's phishing sign) sit to the right: that code "
     "pushes predictions towards phishing. Blue dots (code 1) sit to the left. Where grey dots "
     "(code 0, suspicious) sit to the right as well, the 'suspicious' level behaves like a phishing sign.")

st.subheader("Explain a single prediction")
st.markdown("Every prediction on the **Detect** page includes its own SHAP explanation: the top "
            "indicators that pushed that particular website towards phishing or legitimate.")

with st.expander("Method notes"):
    st.markdown(
        "- **Tree models** (Random Forest, Gradient Boosting, Decision Tree) use `TreeExplainer`, which "
        "computes exact SHAP values from the trees.\n"
        "- **Logistic regression** uses `LinearExplainer`; its one-hot columns are summed back to the "
        "original indicator (exact, because SHAP values add up).\n"
        "- **AdaBoost** is not supported by `TreeExplainer`, so a model-agnostic permutation explainer "
        "is used.\n"
        "- SHAP explains the selected model **before** probability calibration. Calibration is a "
        "monotonic mapping, so it changes how large the probability is but not which indicators "
        "pushed it up or down.\n"
        "- SHAP shows association learned by the model, not causation.")
