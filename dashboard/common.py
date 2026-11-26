"""Shared helpers for the Streamlit dashboard: theme, API client, data loading, charts."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import requests
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from networksecurity.config import Settings  # noqa: E402

SETTINGS = Settings.from_env()
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

# Colours: categorical palette validated for colour-vision deficiency on the navy surface.
SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c"]
PHISHING = "#e66767"
LEGITIMATE = "#3987e5"
SUSPICIOUS = "#898781"
STATUS = {"ok": "#0ca30c", "warning": "#fab219", "alert": "#d03b3b"}
STATUS_ICON = {"ok": "✔", "warning": "▲", "alert": "✖"}
INK, INK_2, MUTED, GRID = "#e6ecf5", "#9fb0c8", "#6f819b", "#22314a"

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1280px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.eyebrow {color:#6f819b; text-transform:uppercase; font-size:.75rem; letter-spacing:.12em; margin-bottom:.2rem;}
.lede {color:#9fb0c8; font-size:1.02rem; max-width: 60rem;}
.card {background:#111c2e; border:1px solid #1e2c44; border-radius:12px; padding:1rem 1.1rem; height:100%;}
.card h4 {margin:0 0 .35rem 0; font-size:.95rem;}
.card p {color:#9fb0c8; margin:0; font-size:.88rem;}
.kpi {background:#111c2e; border:1px solid #1e2c44; border-radius:12px; padding:.85rem 1rem;}
.kpi .label {color:#9fb0c8; font-size:.8rem;}
.kpi .value {font-size:1.7rem; font-weight:650; color:#e6ecf5; line-height:1.25;}
.kpi .sub {color:#6f819b; font-size:.75rem;}
.verdict {border-radius:14px; padding:1.1rem 1.3rem; border:1px solid; margin-bottom:.6rem;}
.verdict.phishing {background:rgba(230,103,103,.10); border-color:#e66767;}
.verdict.legitimate {background:rgba(57,135,229,.10); border-color:#3987e5;}
.verdict.uncertain {background:rgba(237,161,0,.10); border-color:#eda100;}
.verdict .title {font-size:1.45rem; font-weight:700;}
.verdict .detail {color:#c3cede; font-size:.92rem;}
.badge {display:inline-block; padding:.1rem .55rem; border-radius:999px; font-size:.78rem; font-weight:600;
        border:1px solid currentColor;}
.note {background:#0f1b2d; border-left:3px solid #3987e5; padding:.6rem .9rem; border-radius:6px;
       color:#9fb0c8; font-size:.88rem;}
.step {background:#111c2e; border:1px solid #1e2c44; border-radius:10px; padding:.7rem .8rem; font-size:.85rem;}
.step b {color:#e6ecf5;} .step span {color:#9fb0c8;}
</style>
"""


def _altair_theme() -> dict[str, Any]:
    font = "Segoe UI, system-ui, sans-serif"
    return {"config": {
        "background": "transparent",
        "view": {"stroke": "transparent"},
        "font": font,
        "axis": {"labelColor": INK_2, "titleColor": INK_2, "gridColor": GRID, "domainColor": "#34465f",
                 "tickColor": "#34465f", "labelFontSize": 11, "titleFontSize": 12,
                 "titleFontWeight": 500},
        "legend": {"labelColor": INK_2, "titleColor": INK_2, "labelFontSize": 11, "orient": "top",
                   "titleFontWeight": 500},
        "title": {"color": INK, "anchor": "start", "fontSize": 14, "fontWeight": 600},
        "range": {"category": SERIES},
        "line": {"strokeWidth": 2},
        "point": {"size": 70, "filled": True},
        "bar": {"cornerRadiusEnd": 3},
    }}


alt.themes.register("phishing_dark", _altair_theme)
alt.themes.enable("phishing_dark")


def page_setup(title: str, icon: str = "🛡️") -> None:
    st.set_page_config(page_title=f"{title} · Phishing Detection", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("### 🛡️ PhishGuard ML")
        st.caption("Phishing website detection with machine learning and MLOps")
        status = api_status()
        if status.get("ok"):
            version = status.get("model_version") or "no model"
            st.success(f"API online · model {version}", icon="✅")
        else:
            st.error("API offline. Start it with `uvicorn app:app --port 8000`.", icon="⚠️")
        st.caption(f"API: {API_URL}")


def header(eyebrow: str, title: str, lede: str) -> None:
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="lede">{lede}</p>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> str:
    return (f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>'
            f'<div class="sub">{sub}</div></div>')


def kpi_row(items: list[tuple[str, str, str]]) -> None:
    for col, (label, value, sub) in zip(st.columns(len(items)), items):
        col.markdown(kpi(label, value, sub), unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def status_badge(status: str) -> str:
    color = STATUS.get(status, MUTED)
    return f'<span class="badge" style="color:{color}">{STATUS_ICON.get(status, "")} {status}</span>'


def empty_state(what: str, command: str) -> None:
    st.info(f"{what} not found yet. Generate it with:\n\n`{command}`", icon="ℹ️")


# ------------------------------------------------------------------ data access

@st.cache_data(ttl=20, show_spinner=False)
def load_json(path: str) -> Any | None:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def report(name: str) -> Any | None:
    return load_json(str(SETTINGS.reports_dir / name))


def registry() -> dict[str, Any] | None:
    return load_json(str(SETTINGS.model_store_dir / "registry.json"))


@st.cache_data(ttl=10, show_spinner=False)
def api_status() -> dict[str, Any]:
    try:
        r = requests.get(f"{API_URL}/health", timeout=2)
        return {"ok": 200 <= r.status_code < 300, **r.json()}
    except (requests.RequestException, ValueError):
        return {"ok": False}


def api_call(method: str, path: str, **kwargs) -> tuple[Any | None, str | None]:
    """Returns (json, error_message)."""
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=60, **kwargs)
    except requests.RequestException:
        return None, f"Could not reach the API at {API_URL}. Is it running?"
    try:
        body = response.json()
    except ValueError:
        body = {"detail": response.text}
    if 200 <= response.status_code < 300:
        return body, None
    if response.status_code == 422 and isinstance(body, dict):
        issues = body.get("issues") or body.get("detail")
        if isinstance(issues, list):
            lines = [i.get("message") or f"{'.'.join(map(str, i.get('loc', [])))}: {i.get('msg')}"
                     for i in issues]
            return None, "Invalid input:\n- " + "\n- ".join(lines)
    return None, f"API error {response.status_code}: {body.get('detail', body)}"


def pct(value: float | None, digits: int = 1) -> str:
    return "–" if value is None else f"{value * 100:.{digits}f}%"


def num(value: float | None, digits: int = 3) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


# ------------------------------------------------------------------ charts

def contribution_chart(contributions: list[dict[str, Any]], units: str, top_n: int = 12):
    df = pd.DataFrame(contributions[:top_n])
    df["pushes towards"] = df["shap"].apply(lambda v: "phishing" if v > 0 else "legitimate")
    df["label"] = df["feature"] + " = " + df["value"].astype(str)
    return alt.Chart(df).mark_bar(height=16).encode(
        x=alt.X("shap:Q", title=f"SHAP contribution ({units})  ←legitimate · phishing→"),
        y=alt.Y("label:N", sort=alt.EncodingSortField("shap", op="max", order="descending"),
                title=None),
        color=alt.Color("pushes towards:N",
                        scale=alt.Scale(domain=["phishing", "legitimate"], range=[PHISHING, LEGITIMATE]),
                        legend=alt.Legend(title="Pushes towards")),
        tooltip=[alt.Tooltip("feature:N"), alt.Tooltip("value:Q", title="code"),
                 alt.Tooltip("shap:Q", format="+.4f", title="contribution")],
    ).properties(height=max(220, 26 * len(df)))


def probability_bar(probability: float, threshold: float,
                    low: float | None = None, high: float | None = None):
    """Probability bar with the decision threshold; optionally a band for an uncertainty range."""
    df = pd.DataFrame({"part": ["phishing"], "p": [probability]})
    base = alt.Chart(pd.DataFrame({"x": [0], "x2": [1]})).mark_bar(color="#1e2c44", height=18).encode(
        x=alt.X("x:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", title=None, values=[0, 0.25, 0.5, 0.75, 1])),
        x2="x2:Q")
    fill = alt.Chart(df).mark_bar(height=18, color=PHISHING if probability >= threshold else LEGITIMATE
                                  ).encode(x="p:Q", tooltip=[alt.Tooltip("p:Q", format=".1%",
                                                                         title="P(phishing)")])
    rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(color=INK, strokeWidth=2,
                                                                   strokeDash=[4, 3]).encode(
        x="t:Q", tooltip=[alt.Tooltip("t:Q", title="decision threshold")])
    layers = base + fill + rule
    if low is not None and high is not None and high > low:
        band = alt.Chart(pd.DataFrame({"lo": [low], "hi": [high]})).mark_rule(
            color="#eda100", strokeWidth=6, opacity=0.9).encode(
            x="lo:Q", x2="hi:Q",
            tooltip=[alt.Tooltip("lo:Q", format=".1%", title="lowest"),
                     alt.Tooltip("hi:Q", format=".1%", title="highest")])
        layers = layers + band
    return layers.properties(height=48)
