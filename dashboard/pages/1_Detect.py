"""Phishing detection: check a URL (experimental), or enter the 30 indicators yourself."""
import html

import pandas as pd
import streamlit as st

from common import (
    SETTINGS,
    api_call,
    contribution_chart,
    header,
    note,
    page_setup,
    pct,
    probability_bar,
)
from networksecurity.components.data_validation import DataSchema
from networksecurity.serving.schemas import FEATURE_DESCRIPTIONS, FEATURE_GROUPS

page_setup("Detect", "🔎")
header("Phishing detection", "Check a website",
       "Paste a URL to check it with the URL model, or set the 30 "
       "indicators yourself. The model returns a calibrated probability of phishing and the "
       "indicators that pushed the decision either way.")

schema = DataSchema.load(SETTINGS.schema_path)
CODE_NAMES = {-1: "phishing sign", 0: "suspicious", 1: "legitimate sign"}
STATUS_LABEL = {"measured": "measured", "adapted": "measured (adapted rule)",
                "unavailable": "not measurable"}


@st.cache_data(show_spinner=False)
def dataset_examples() -> pd.DataFrame:
    return pd.read_csv(SETTINGS.data_file_path)


def set_inputs(values: dict) -> None:
    for name, value in values.items():
        st.session_state[f"f_{name}"] = int(value)


def verdict_box(kind: str, title: str, detail: str) -> None:
    icons = {"phishing": "✖", "legitimate": "✔", "uncertain": "?"}
    st.markdown(f'<div class="verdict {kind}"><div class="title">{icons[kind]} {html.escape(title)}</div>'
                f'<div class="detail">{detail}</div></div>', unsafe_allow_html=True)


def show_explanation(exp: dict) -> None:
    left, right = st.columns([1.4, 1])
    with left:
        st.markdown("**Why? Largest contributions (SHAP)**")
        st.altair_chart(contribution_chart(exp["contributions"], exp["output_units"]),
                        use_container_width=True, theme=None)
    with right:
        st.markdown("**Top signs of phishing**")
        for c in exp["top_phishing_factors"][:5]:
            st.markdown(f"- `{c['feature']}` = {c['value']} → +{c['shap']:.3f}  \n"
                        f"  <small>{FEATURE_DESCRIPTIONS[c['feature']]}</small>", unsafe_allow_html=True)
        if not exp["top_phishing_factors"]:
            st.caption("None")
        st.markdown("**Top signs of legitimacy**")
        for c in exp["top_legitimate_factors"][:5]:
            st.markdown(f"- `{c['feature']}` = {c['value']} → {c['shap']:.3f}  \n"
                        f"  <small>{FEATURE_DESCRIPTIONS[c['feature']]}</small>", unsafe_allow_html=True)
        if not exp["top_legitimate_factors"]:
            st.caption("None")
    note(f"SHAP explains the selected model's output in <b>{exp['output_units']}</b> "
         f"(base value {exp['base_value']:.3f} → this website {exp['model_output']:.3f}). "
         "The displayed probability is calibrated afterwards; calibration is monotonic, so the "
         "direction of every contribution is unchanged.")
    with st.expander("All 30 contributions"):
        st.dataframe(pd.DataFrame(exp["contributions"]), hide_index=True, use_container_width=True)


tab_url, tab_single, tab_batch = st.tabs(["Check a URL", "Enter indicators (2012 model)", "Batch (CSV)"])

# ------------------------------------------------------------------ URL
with tab_url:
    with st.form("url_form"):
        url = st.text_input("Website address", placeholder="https://www.example.com/login")
        go = st.form_submit_button("Analyse URL", type="primary", use_container_width=True)
    st.caption("The URL model judges the site name (trained on recent phishing and legitimate sites); "
               "well-known sites are recognised from the Tranco top-sites list. The page is also fetched "
               "(text only, no scripts run) to show the 2012 indicators for comparison. Do not enter "
               "links that contain personal tokens or passwords.")
    if go and url.strip():
        with st.spinner("Checking the URL..."):
            data, error = api_call("POST", "/predict/url", json={"url": url.strip()})
        if error:
            st.session_state.pop("url_result", None)
            st.error(error)
        else:
            st.session_state["url_result"] = data

    data = st.session_state.get("url_result")
    if data:
        um = data["url_model"]
        tm = um["test_metrics"]
        if um["basis"] == "allowlist":
            verdict_box("legitimate", "Well-known site",
                        f"{html.escape(um['allowlist_reason'])} · site <b>{html.escape(um['site'])}</b>")
        else:
            is_phish = um["verdict"] == "phishing"
            verdict_box("phishing" if is_phish else "legitimate",
                        "Likely PHISHING" if is_phish else "No phishing signs in the site name",
                        f"Probability of phishing <b>{pct(um['phishing_probability'])}</b> for the site "
                        f"<b>{html.escape(um['site'])}</b> · threshold {um['threshold']:.2f} · URL model "
                        f"{um['model_version']} ({html.escape(um['model'])})")
            st.altair_chart(probability_bar(um["phishing_probability"], um["threshold"]),
                            use_container_width=True, theme=None)
        st.caption(f"URL model on test sites it never saw: F1 {tm['f1']:.3f}, precision "
                   f"{tm['precision']:.3f}, recall {tm['recall']:.3f}, ROC-AUC {tm['roc_auc']:.3f}, "
                   f"false-positive rate {pct(tm['false_positive_rate'])}. It judges the site name only, "
                   "so a phishing page on an innocent-looking domain can still pass.")

        exp = um["explanation"]
        if um["basis"] == "model" and exp.get("available"):
            left, right = st.columns(2)
            with left:
                st.markdown("**Parts of the name that point to phishing**")
                for c in exp["top_phishing"]:
                    st.markdown(f"- {html.escape(c['feature'])} → +{c['contribution']:.2f}")
                if not exp["top_phishing"]:
                    st.caption("None")
            with right:
                st.markdown("**Parts of the name that point to a normal site**")
                for c in exp["top_legitimate"]:
                    st.markdown(f"- {html.escape(c['feature'])} → {c['contribution']:.2f}")
                if not exp["top_legitimate"]:
                    st.caption("None")
        note(html.escape(data["notice"]))

        with st.expander("Page indicators and the 2012 indicator model (for comparison)"):
            page, ind = data["page_analysis"], data["indicator_model"]
            if page is None:
                st.info(f"The page was not analysed: {data['page_analysis_error']}")
            else:
                if ind:
                    rng = ind["probability_range"]
                    st.markdown(f"2012 indicator model: probability of phishing "
                                f"{pct(ind['phishing_probability'])} (range {pct(rng['min'])} to "
                                f"{pct(rng['max'])}), {page['measured_count']} of 30 indicators measured. "
                                "This model was trained on 2012 data and does not recognise modern "
                                "phishing, so it does not decide the verdict.")
                if page["final_url"] != page["url"]:
                    st.caption(f"{page['url']} → {page['final_url']} after {page['redirects']} redirect(s).")
                table = pd.DataFrame(page["indicators"])
                table["value"] = table.apply(lambda r: "unknown" if pd.isna(r["value"])
                                             else f"{int(r['value']):+d} · {CODE_NAMES[int(r['value'])]}"
                                             if int(r["value"]) else "0 · suspicious", axis=1)
                table["status"] = table["status"].map(STATUS_LABEL)
                st.dataframe(table[["feature", "value", "status", "evidence"]], hide_index=True,
                             use_container_width=True, height=420,
                             column_config={"evidence": st.column_config.TextColumn(width="large")})

# ------------------------------------------------------------------ manual indicators
with tab_single:
    st.markdown("**Start from**")
    c1, c2, c3, _ = st.columns([1.3, 1.2, 1.2, 1.3])
    data = dataset_examples()
    if c1.button("All legitimate signs", use_container_width=True):
        set_inputs({f: max(schema.allowed_values[f]) for f in schema.feature_columns})
    if c2.button("Phishing example", use_container_width=True,
                 help="A random website labelled phishing in the dataset"):
        row = data[data["Result"] == -1].sample(1).iloc[0]
        set_inputs(row.drop("Result").to_dict())
        st.session_state["example_label"] = "phishing"
    if c3.button("Legitimate example", use_container_width=True,
                 help="A random website labelled legitimate in the dataset"):
        row = data[data["Result"] == 1].sample(1).iloc[0]
        set_inputs(row.drop("Result").to_dict())
        st.session_state["example_label"] = "legitimate"
    if st.session_state.get("example_label"):
        st.caption(f"Loaded a dataset row labelled **{st.session_state['example_label']}**. "
                   "You can change any value before predicting.")

    for name in schema.feature_columns:
        st.session_state.setdefault(f"f_{name}", max(schema.allowed_values[name]))

    with st.form("indicators"):
        tabs = st.tabs(list(FEATURE_GROUPS))
        for tab, (group, features) in zip(tabs, FEATURE_GROUPS.items()):
            with tab:
                cols = st.columns(3)
                for i, name in enumerate(features):
                    codes = list(schema.allowed_values[name])
                    cols[i % 3].selectbox(
                        name, codes, key=f"f_{name}", help=FEATURE_DESCRIPTIONS[name],
                        format_func=lambda c: f"{c:+d}  ·  {CODE_NAMES[c]}" if c else "0  ·  suspicious",
                    )
        submitted = st.form_submit_button("Analyse website", type="primary", use_container_width=True)

    if submitted:
        payload = {name: int(st.session_state[f"f_{name}"]) for name in schema.feature_columns}
        with st.spinner("Scoring and explaining..."):
            result, error = api_call("POST", "/predict", json=payload, params={"explain": "true"})
        if error:
            st.error(error)
        else:
            st.session_state["last_result"] = result

    result = st.session_state.get("last_result")
    if result:
        is_phish = result["is_phishing"]
        verdict_box("phishing" if is_phish else "legitimate",
                    "Likely PHISHING" if is_phish else "Likely LEGITIMATE",
                    f"Calibrated probability of phishing: <b>{pct(result['phishing_probability'])}</b>"
                    f" · decision threshold {result['threshold']:.2f} · model {result['model_version']}")
        st.altair_chart(probability_bar(result["phishing_probability"], result["threshold"]),
                        use_container_width=True, theme=None)
        show_explanation(result["explanation"])

# ------------------------------------------------------------------ batch
with tab_batch:
    st.markdown("Upload a CSV with the 30 indicator columns (as in `valid_data/test.csv`). "
                "A `Result` column, if present, is ignored.")
    upload = st.file_uploader("CSV file", type=["csv"])
    if upload is not None:
        result, error = api_call("POST", "/predict/file", params={"format": "json"},
                                 files={"file": (upload.name, upload.getvalue(), "text/csv")})
        if error:
            st.error(error)
        else:
            table = pd.read_csv(upload)
            preds = pd.DataFrame(result["predictions"])
            table.insert(0, "prediction", preds["prediction"])
            table.insert(1, "phishing_probability", preds["phishing_probability"])
            n_phish = int((preds["prediction"] == "phishing").sum())
            st.success(f"Scored {result['count']} websites with model {result['model_version']}: "
                       f"{n_phish} phishing, {result['count'] - n_phish} legitimate.")
            st.dataframe(table, hide_index=True, use_container_width=True)
            st.download_button("Download results", table.to_csv(index=False), "predictions.csv",
                               "text/csv")
