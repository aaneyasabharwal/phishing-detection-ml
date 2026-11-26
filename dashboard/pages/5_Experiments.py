"""Experiment tracking: MLflow runs, hyperparameters, model versions and the audit trail."""
import pandas as pd
import streamlit as st

from common import SETTINGS, api_call, empty_state, header, note, page_setup, registry, status_badge

page_setup("Experiments", "🧪")
header("Experiment tracking", "Runs, versions and approvals",
       "Every training run is tracked in MLflow; every model version is stored with its metrics, "
       "data fingerprint and code version, and is only served after passing the acceptance gate.")

reg = registry()
if not reg:
    empty_state("The model registry", "python main.py")
    st.stop()

# ------------------------------------------------------------------ local model store
st.subheader("Model versions")
rows = []
for version, info in sorted(reg["versions"].items(), reverse=True):
    rows.append({"version": version, "status": info["status"], "model": info.get("model"),
                 "test F1": info.get("test_f1"), "test recall": info.get("test_recall"),
                 "test ROC-AUC": info.get("test_roc_auc"), "CV F1": info.get("cv_f1"),
                 "trigger": info.get("trigger"), "created": info.get("created_at", "")[:19],
                 "MLflow version": info.get("mlflow_model_version")})
versions = pd.DataFrame(rows)
st.dataframe(versions, hide_index=True, use_container_width=True)
st.markdown(f"Champion (served by the API): {status_badge('ok')} **{reg['champion'] or 'none'}**",
            unsafe_allow_html=True)

chosen = st.selectbox("Inspect version", list(versions["version"]))
info = reg["versions"][chosen]
if "gate" in info:
    gate = pd.DataFrame(info["gate"]["checks"])
    gate["result"] = gate["passed"].map({True: "✔ pass", False: "✖ fail"})
    st.dataframe(gate[["name", "value", "rule", "limit", "result"]], hide_index=True,
                 use_container_width=True)

with st.expander("Audit trail (registrations, approvals, promotions)"):
    st.dataframe(pd.DataFrame(reg["events"]).iloc[::-1], hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ MLflow
st.subheader("MLflow runs")
try:
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=SETTINGS.mlflow_tracking_uri)
    experiment = client.get_experiment_by_name(SETTINGS.mlflow_experiment)
except Exception as exc:  # MLflow DB missing or unreadable
    experiment, client = None, None
    st.warning(f"MLflow tracking store not available: {exc}")

if experiment is not None:
    all_runs = client.search_runs([experiment.experiment_id],
                                  order_by=["attributes.start_time DESC"], max_results=500)
    parents = [r for r in all_runs if "mlflow.parentRunId" not in r.data.tags][:50]
    run_rows = [{"run": r.info.run_name, "started": pd.to_datetime(r.info.start_time, unit="ms"),
                 "model version": r.data.tags.get("model_version"),
                 "selected": r.data.params.get("selected_model"),
                 "trigger": r.data.tags.get("trigger"),
                 "test F1": r.data.metrics.get("test_f1"), "test recall": r.data.metrics.get("test_recall"),
                 "test ROC-AUC": r.data.metrics.get("test_roc_auc"),
                 "git commit": (r.data.tags.get("git_commit") or "")[:8], "run id": r.info.run_id}
                for r in parents]
    st.dataframe(pd.DataFrame(run_rows), hide_index=True, use_container_width=True)

    if parents:
        options = {f"{r.info.run_name} ({r.info.run_id[:8]})": r.info.run_id for r in parents}
        run_id = options[st.selectbox("Candidate models of run", list(options))]
        children = client.search_runs([experiment.experiment_id],
                                      filter_string=f"tags.mlflow.parentRunId = '{run_id}'")
        child_rows = []
        for r in children:
            row = {"model": r.info.run_name, "CV F1": r.data.metrics.get("cv_f1"),
                   "CV ROC-AUC": r.data.metrics.get("cv_roc_auc"),
                   "train-CV gap": r.data.metrics.get("overfit_gap_f1"),
                   "tuning (s)": r.data.metrics.get("search_seconds")}
            row["best hyperparameters"] = ", ".join(
                f"{k}={v}" for k, v in sorted(r.data.params.items()) if k != "configurations_tried")
            child_rows.append(row)
        st.dataframe(pd.DataFrame(child_rows).sort_values("CV F1", ascending=False),
                     hide_index=True, use_container_width=True)

    try:
        # search_model_versions does not return aliases in MLflow 2.x; fetch each version.
        reg_versions = [client.get_model_version(SETTINGS.registered_model_name, v.version)
                        for v in client.search_model_versions(
                            f"name='{SETTINGS.registered_model_name}'")]
        st.markdown("**MLflow model registry**")
        st.dataframe(pd.DataFrame([{"version": v.version, "aliases": ", ".join(v.aliases),
                                    "approval": v.tags.get("approval_status"),
                                    "local version": v.tags.get("local_version"),
                                    "model": v.tags.get("model"), "run id": v.run_id}
                                   for v in reg_versions]), hide_index=True, use_container_width=True)
    except Exception:
        pass
    st.caption(f"Open the full MLflow UI with: `mlflow ui --backend-store-uri {SETTINGS.mlflow_tracking_uri}`")

# ------------------------------------------------------------------ admin
st.subheader("Administration")
note("Retraining and promotion are protected API endpoints. They need the administrator key "
     "(the <code>ADMIN_API_KEY</code> environment variable of the API). A new model is only promoted "
     "if it passes the acceptance gate.")
with st.form("admin"):
    key = st.text_input("Administrator API key", type="password")
    action = st.radio("Action", ["Retrain (validated, promotes only if it passes the gate)",
                                 "Promote an approved version", "Reload the served model"])
    target = st.selectbox("Version to promote", list(versions["version"]))
    go = st.form_submit_button("Run", type="primary")
if go:
    headers = {"X-API-Key": key}
    if action.startswith("Retrain"):
        result, error = api_call("POST", "/admin/retrain", headers=headers)
    elif action.startswith("Promote"):
        result, error = api_call("POST", f"/admin/promote/{target}", headers=headers)
    else:
        result, error = api_call("POST", "/admin/reload", headers=headers)
    if error:
        st.error(error)
    else:
        st.success(result)
        st.cache_data.clear()
