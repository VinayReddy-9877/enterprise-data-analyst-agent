from __future__ import annotations

import hashlib
import html
import json
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audit import make_audit_event
from src.business import answer as business_answer
from src.category_analysis import answer_category, category_data, interpret_category
from src.warehouse import load_sources, order_fact, scoped_fact, RAW
from src.data_loader import load_files
from src.data_quality import data_health_score
from src.experiment_analysis import two_proportion_ztest
from src.forecasting import holt_winters_forecast
from src.llm_agent import (
    GeminiNotConfiguredError,
    configured_model,
    generate_sql,
    summarize_result,
)
from src.orchestrator import build_plan
from src.profiler import build_schema_catalog, column_profile, table_profile
from src.semantic_layer import SemanticLayer
from src.sql_engine import DuckDBEngine, UnsafeSQLError
from src.postgres_engine import PostgresEngine, connection_settings
from src.statistics import correlation_matrix, welch_ttest
from src.visualization import auto_chart


# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="Advanced AI Data Analyst Copilot",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# VISUAL DESIGN
# =============================================================================

st.markdown(
    """
<style>
:root {
    --sidebar: #061d30;
    --sidebar-deep: #041624;
    --panel: rgba(7, 28, 49, .70);
    --panel-light: rgba(41, 83, 143, .36);
    --border: rgba(132, 188, 232, .20);
    --text: #f7fbff;
    --muted: #9bb8d1;
    --cyan: #36dcff;
    --blue: #4b93ff;
    --purple: #b04dff;
    --red: #ff5d73;
    --green: #38d996;
}

html, body, [class*="css"] {
    font-family: Inter, ui-sans-serif, system-ui, -apple-system,
                 BlinkMacSystemFont, "Segoe UI", sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 91% 12%, rgba(126, 46, 245, .43), transparent 30%),
        radial-gradient(circle at 68% 4%, rgba(55, 122, 255, .27), transparent 34%),
        linear-gradient(115deg, #07516e 0%, #0a4974 38%, #273d91 72%, #431a99 100%);
    color: var(--text);
}

.block-container {
    max-width: 1520px !important;
    padding-top: 2.4rem !important;
    padding-bottom: 3rem !important;
}

/* Streamlit chrome */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--sidebar), var(--sidebar-deep));
    border-right: 1px solid rgba(115, 174, 215, .13);
}
section[data-testid="stSidebar"] > div {
    padding-top: 1.4rem;
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: #f3f9ff;
}

.brand-wrap {
    padding: .3rem 0 1.3rem 0;
}
.brand-title {
    font-weight: 900;
    font-size: 1.05rem;
    color: #fff;
    letter-spacing: -.02em;
}
.brand-spark {
    color: var(--cyan);
    margin-right: .42rem;
    text-shadow: 0 0 15px rgba(54,220,255,.75);
}
.brand-subtitle {
    color: #7697b3;
    font-size: .72rem;
    margin-top: .28rem;
}

/* Hero */
.hero-title {
    font-size: clamp(2.6rem, 4.2vw, 4.4rem);
    line-height: 1.03;
    letter-spacing: -.055em;
    font-weight: 920;
    margin: 0;
    color: #fff;
}
.hero-gradient {
    background: linear-gradient(90deg, #24d8ff 0%, #75aaff 48%, #bc50ff 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-process {
    color: #91aec8;
    font-size: .82rem;
    font-weight: 750;
    margin-top: 1.1rem;
    letter-spacing: .015em;
}
.hero-banner {
    background: linear-gradient(90deg, rgba(37, 123, 202, .36), rgba(74, 84, 189, .40));
    border: 1px solid rgba(111, 185, 239, .14);
    border-radius: 10px;
    padding: 1rem 1.15rem;
    color: #61b9ff;
    margin: 1.4rem 0 1rem 0;
}

/* Cards */
.glass-card {
    background: linear-gradient(145deg, rgba(6, 26, 45, .73), rgba(16, 32, 68, .56));
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 1rem 1.1rem;
    box-shadow: 0 18px 42px rgba(0,0,0,.12);
}
.glass-title {
    font-weight: 850;
    color: #fff;
}
.glass-muted {
    color: var(--muted);
    font-size: .77rem;
    margin-top: .25rem;
}

/* Dataset sidebar card */
.dataset-card {
    background: rgba(14, 42, 65, .58);
    border: 1px solid rgba(122, 183, 226, .18);
    border-radius: 12px;
    padding: .85rem .9rem;
    margin-top: .8rem;
}
.dataset-label {
    color: #7da2c0;
    font-size: .65rem;
    font-weight: 800;
    letter-spacing: .08em;
}
.dataset-name {
    color: #fff;
    font-weight: 850;
    margin-top: .28rem;
    overflow-wrap: anywhere;
}
.dataset-meta {
    color: #a9c0d5;
    font-size: .74rem;
    margin-top: .3rem;
}

/* Inputs */
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stNumberInput"] input,
[data-baseweb="select"] > div {
    background: rgba(12, 19, 32, .88) !important;
    color: #fff !important;
    border-color: rgba(137, 173, 207, .21) !important;
    border-radius: 11px !important;
}
[data-testid="stTextInput"] input {
    min-height: 55px;
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder {
    color: #7c899d !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    min-height: 43px;
    border-radius: 11px;
    border: 1px solid rgba(128, 190, 234, .25);
    background: rgba(15, 65, 101, .42);
    color: #fff;
    font-weight: 760;
    transition: all .16s ease;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: rgba(56, 219, 255, .74);
    color: #fff;
    background: rgba(29, 101, 147, .57);
    transform: translateY(-1px);
}
button[kind="primary"] {
    background: linear-gradient(90deg, #168fcb, #5267df) !important;
    border-color: rgba(75, 219, 255, .45) !important;
}

/* Metrics */
[data-testid="stMetric"] {
    background: rgba(6, 27, 48, .58);
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: .9rem 1rem;
}
[data-testid="stMetricLabel"] {
    color: #9ab5cc !important;
}
[data-testid="stMetricValue"] {
    color: #fff !important;
}

/* Upload */
[data-testid="stFileUploaderDropzone"] {
    background: rgba(5, 13, 23, .88);
    border: 1px solid rgba(127, 176, 215, .17);
    border-radius: 11px;
}
[data-testid="stFileUploaderDropzoneInstructions"] span {
    color: #c9d9e8 !important;
}

/* Radio navigation */
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: .18rem .35rem;
    border-radius: 8px;
    margin: .02rem 0;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(52, 120, 166, .13);
}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    font-size: .84rem;
    font-weight: 650;
}

/* Tables and expanders */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}
[data-testid="stExpander"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    background: rgba(7, 27, 47, .45);
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 11px;
    background: rgba(7, 27, 47, .72);
}

/* Robot */
.robot-panel {
    min-height: 370px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}
.robot {
    position: relative;
    width: 196px;
    height: 270px;
    margin-bottom: .45rem;
    filter: drop-shadow(0 18px 24px rgba(0,0,0,.16));
}
.robot-antenna {
    position: absolute;
    width: 7px;
    height: 42px;
    left: 94px;
    top: 2px;
    background: #7cc8ff;
    border-radius: 8px;
}
.robot-antenna:before {
    content: "";
    position: absolute;
    width: 18px;
    height: 18px;
    left: -5px;
    top: -5px;
    border-radius: 50%;
    background: #34e0ff;
    box-shadow: 0 0 18px rgba(52,224,255,.9);
}
.robot-head {
    position: absolute;
    width: 145px;
    height: 95px;
    left: 25px;
    top: 37px;
    border-radius: 43px;
    background: linear-gradient(145deg, #d9efff, #8aafcb);
    border: 5px solid rgba(235,248,255,.82);
}
.robot-face {
    position: absolute;
    inset: 13px 16px;
    background: #071a31;
    border-radius: 34px;
}
.robot-eye {
    position: absolute;
    width: 18px;
    height: 30px;
    top: 21px;
    border-radius: 50%;
    background: #36e3ff;
    box-shadow: 0 0 15px rgba(54,227,255,.95);
}
.robot-eye.left {left: 26px;}
.robot-eye.right {right: 26px;}
.robot-smile {
    position: absolute;
    width: 34px;
    height: 11px;
    left: 39px;
    top: 52px;
    border-bottom: 3px solid #38e6ff;
    border-radius: 0 0 50% 50%;
}
.robot-body {
    position: absolute;
    width: 103px;
    height: 116px;
    left: 46px;
    top: 142px;
    border-radius: 34px 34px 25px 25px;
    background: linear-gradient(155deg, #bed9ed, #7da3c2);
}
.robot-chest {
    position: absolute;
    width: 47px;
    height: 20px;
    left: 28px;
    top: 32px;
    border-radius: 10px;
    background: #507797;
}
.robot-arm {
    position: absolute;
    width: 28px;
    height: 93px;
    top: 151px;
    border-radius: 20px;
    background: linear-gradient(#bed9ed, #79a0bf);
}
.robot-arm.left {left: 12px; transform: rotate(8deg);}
.robot-arm.right {right: 12px; transform: rotate(-8deg);}
.robot-status {
    font-size: 1.09rem;
    font-weight: 900;
    color: #fff;
}
.robot-sub {
    color: #b1c5da;
    font-size: .77rem;
    margin-top: .45rem;
    text-align: center;
}

/* AI answer */
.answer-card {
    background: rgba(5, 25, 45, .65);
    border: 1px solid rgba(113, 186, 235, .20);
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    margin-top: .9rem;
}
.answer-label {
    color: #79d8ff;
    font-size: .68rem;
    font-weight: 850;
    letter-spacing: .09em;
}
.answer-main {
    color: #fff;
    font-size: 1.0rem;
    margin-top: .4rem;
    line-height: 1.55;
}

/* Headings */
h1, h2, h3, h4 {color: #fff;}
[data-testid="stCaptionContainer"] p {color: var(--muted) !important;}

@media (max-width: 900px) {
    .hero-title {font-size: 2.65rem;}
    .robot-panel {min-height: 270px;}
}
</style>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# SESSION STATE
# =============================================================================

DEFAULT_STATE: dict[str, Any] = {
    "tables": {},
    "engine": None,
    "audit_events": [],
    "saved_insights": [],
    "page": "Ask Copilot",
    "question_text": "",
    "source_hash": None,
    "source_name": None,
    "last_ai_result": None,
    "managed": False,
    "workspace_role": "Analyst",
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value

if st.session_state.engine is None:
    st.session_state.engine = DuckDBEngine()


# =============================================================================
# DATA HELPERS
# =============================================================================

def register_tables(
    tables: dict[str, pd.DataFrame],
    source_name: str,
    source_hash: str | None = None,
) -> None:
    engine = DuckDBEngine()
    engine.register_tables(tables)

    old_engine = st.session_state.engine
    if old_engine is not None:
        old_engine.close()
    st.session_state.tables = tables
    st.session_state.engine = engine
    st.session_state.source_name = source_name
    st.session_state.source_hash = source_hash
    st.session_state.audit_events = []
    st.session_state.last_ai_result = None
    st.session_state.saved_insights = []
    st.session_state.managed = False


def upload_digest(uploads) -> str:
    digest = hashlib.sha256()
    for upload in uploads:
        digest.update(upload.name.encode("utf-8"))
        digest.update(upload.getvalue())
    return digest.hexdigest()


def load_uploads(uploads) -> None:
    tables = load_files(uploads, auto_header=True)
    register_tables(
        tables,
        source_name=", ".join(upload.name for upload in uploads),
        source_hash=upload_digest(uploads),
    )


@st.cache_data(show_spinner="Preparing Olist order data...")
def load_order_data():
    return order_fact(load_sources())


@st.cache_data(show_spinner="Preparing product category data...")
def load_category_items():
    return category_data(load_sources())[2]


def load_verified_demo():
    connection_settings()  # Load local PostgreSQL settings.
    engine = PostgresEngine()
    role = engine.role
    frame = scoped_fact(load_order_data(), role)
    # The local source supplies independent verification; SQL runs in PostgreSQL.
    count = engine.execute("SELECT COUNT(*) AS value FROM order_fact").iloc[0, 0]
    if count != len(frame):
        raise ValueError("PostgreSQL warehouse and local Olist scope disagree. Rebuild the warehouse.")
    register_tables({"order_fact": frame}, "Olist | " + role, source_hash="olist:" + role)
    st.session_state.engine.close()
    st.session_state.engine = engine
    st.session_state.managed = True
    st.session_state.workspace_role = role
    return RAW


def total_rows(tables: dict[str, pd.DataFrame]) -> int:
    return sum(len(frame) for frame in tables.values())


def average_quality(tables: dict[str, pd.DataFrame]) -> float | None:
    if not tables:
        return None
    scores = [data_health_score(frame).score for frame in tables.values()]
    return sum(scores) / len(scores)


def likely_datetime_columns(frame: pd.DataFrame) -> list[str]:
    columns: list[str] = []
    for column in frame.columns:
        name = str(column).lower()
        if any(token in name for token in ("date", "time", "timestamp", "month")):
            columns.append(column)
    return columns


def render_robot(ready: bool) -> None:
    title = "Agent ready" if ready else "Waiting for data"
    subtitle = (
        "Ask a business question or open an analysis workspace."
        if ready
        else "Upload data or load the verified Olist demo."
    )

    st.markdown(
        f"""
<div class="robot-panel">
  <div class="robot">
    <div class="robot-antenna"></div>
    <div class="robot-head">
      <div class="robot-face">
        <div class="robot-eye left"></div>
        <div class="robot-eye right"></div>
        <div class="robot-smile"></div>
      </div>
    </div>
    <div class="robot-body"><div class="robot-chest"></div></div>
    <div class="robot-arm left"></div>
    <div class="robot-arm right"></div>
  </div>
  <div class="robot-status">{title}</div>
  <div class="robot-sub">{subtitle}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def append_audit(
    question: str,
    route: str,
    sql: str,
    row_count: int,
    status: str,
) -> None:
    event = make_audit_event(question, route, sql, row_count, status)
    st.session_state.audit_events.append(event)
    path = ROOT / "artifacts" / "audit.jsonl"
    path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({**event.__dict__, "role": st.session_state.workspace_role if st.session_state.managed else "upload"}) + "\n")


def render_empty_state() -> None:
    st.info(
        "No dataset is loaded yet. Upload CSV/Excel/Parquet from the sidebar "
        "or click **Use verified Olist demo**."
    )


# =============================================================================
# SIDEBAR
# =============================================================================

PAGES = [
    "Ask Copilot",
    "Executive Dashboard",
    "Data Quality",
    "SQL Lab",
    "Statistics",
    "Forecasting",
    "Experiment",
    "Run History",
    "Saved Insights",
    "Settings",
]

with st.sidebar:
    st.markdown(
        """
<div class="brand-wrap">
  <div class="brand-title">
    <span class="brand-spark">✦</span>Data Analyst Copilot
  </div>
  <div class="brand-subtitle">AI-assisted analytics · auditable SQL</div>
</div>
""",
        unsafe_allow_html=True,
    )

    uploads = st.file_uploader(
        "Upload CSV, Excel, or Parquet",
        type=["csv", "xlsx", "xls", "parquet"],
        accept_multiple_files=True,
    )

    if uploads:
        current_digest = upload_digest(uploads)
        if current_digest != st.session_state.source_hash:
            try:
                load_uploads(uploads)
                st.success(f"Loaded {len(st.session_state.tables)} table(s).")
            except Exception as exc:
                st.error(f"Could not load files: {exc}")

    if st.button("Use verified Olist demo", use_container_width=True):
        try:
            demo_path = load_verified_demo()
            st.toast(f"Loaded {demo_path.name}")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

    st.markdown("#### Workspace")

    current_index = (
        PAGES.index(st.session_state.page)
        if st.session_state.page in PAGES
        else 0
    )

    st.session_state.page = st.radio(
        "Workspace navigation",
        PAGES,
        index=current_index,
        label_visibility="collapsed",
    )

    if st.session_state.tables:
        quality = average_quality(st.session_state.tables)
        st.markdown(
            f"""
<div class="dataset-card">
  <div class="dataset-label">CURRENT DATASET</div>
  <div class="dataset-name">{html.escape(str(st.session_state.source_name))}</div>
  <div class="dataset-meta">
    {total_rows(st.session_state.tables):,} rows ·
    {len(st.session_state.tables)} table(s)
    {" · " + f"{quality:.1f} quality" if quality is not None else ""}
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown("")
    if st.button("Reset session", use_container_width=True):
        st.session_state.clear()
        st.rerun()


# =============================================================================
# ACTIVE DATA
# =============================================================================

tables: dict[str, pd.DataFrame] = st.session_state.tables
engine: DuckDBEngine = st.session_state.engine
page = st.session_state.page


# =============================================================================
# ASK COPILOT
# =============================================================================

if page == "Ask Copilot":
    left, right = st.columns([3.55, 1.25], gap="large")

    with left:
        st.markdown(
            """
<h1 class="hero-title">
  Ask your <span class="hero-gradient">Data Copilot</span>
</h1>
<div class="hero-process">
  PLAN → GUARD → ACT → OBSERVE → REPAIR IF NEEDED → SUMMARIZE
</div>
""",
            unsafe_allow_html=True,
        )

        banner = (
            f"{len(tables)} table(s) loaded · "
            f"{total_rows(tables):,} rows ready for analysis."
            if tables
            else "Upload a dataset or select the verified Olist demo."
        )
        st.markdown(
            f'<div class="hero-banner">{banner}</div>',
            unsafe_allow_html=True,
        )

        quick_a, quick_b, quick_c = st.columns(3)

        if quick_a.button("Revenue trend", use_container_width=True):
            st.session_state.question_text = (
                "Show the most important revenue or order-value trend in this dataset."
            )

        if quick_b.button("Customer experience", use_container_width=True):
            st.session_state.question_text = (
                "What does the data show about customer review performance?"
            )

        if quick_c.button("Delivery risk", use_container_width=True):
            st.session_state.question_text = (
                "Which states or segments have the highest late-delivery risk?"
            )

        input_col, action_col = st.columns([10, 1])

        with input_col:
            question = st.text_input(
                "Ask your data copilot",
                key="question_text",
                placeholder="Ask your data copilot...",
                label_visibility="collapsed",
                disabled=not bool(tables),
            )

        with action_col:
            analyze = st.button(
                "➜",
                type="primary",
                use_container_width=True,
                disabled=not bool(tables),
            )

        if analyze and question.strip() and st.session_state.managed:
            try:
                if interpret_category(question) is not None:
                    result = answer_category(question, load_category_items(), engine.execute, engine.role)
                else:
                    result = business_answer(question, tables["order_fact"], engine.execute)
                result.update(question=question, route="governed metric")
                st.session_state.last_ai_result = result
                append_audit(question, "governed metric", result.get("sql", ""), len(result.get("result", [])), result["kind"])
            except Exception as exc:
                append_audit(question, "governed metric", "", 0, "error")
                st.session_state.last_ai_result = {"kind": "error", "message": str(exc)}
        elif analyze and question.strip():
            semantics = SemanticLayer.from_yaml(ROOT / "config" / "metrics.yml")
            plan = build_plan(question, tables, semantics)

            if plan.route != "sql":
                st.session_state.last_ai_result = {
                    "question": question,
                    "route": plan.route,
                    "route_reason": plan.reason,
                    "kind": "route",
                }
            else:
                sql = ""
                try:
                    generated = generate_sql(
                        question,
                        plan.schema_context,
                        plan.semantic_context,
                    )

                    if not generated.can_answer:
                        st.session_state.last_ai_result = {
                            "question": question,
                            "route": plan.route,
                            "kind": "cannot_answer",
                            "message": generated.explanation,
                        }
                    else:
                        sql = generated.sql
                        try:
                            result = engine.execute(sql)
                        except UnsafeSQLError:
                            raise
                        except Exception as first_error:
                            repaired = generate_sql(question + "\nPrevious SQL failed: " + str(first_error)[:500], plan.schema_context, plan.semantic_context)
                            if not repaired.can_answer:
                                raise RuntimeError("Could not repair the query")
                            sql = repaired.sql
                            result = engine.execute(sql)
                        narrative = summarize_result(question, sql, result)

                        st.session_state.last_ai_result = {
                            "question": question,
                            "route": plan.route,
                            "route_reason": plan.reason,
                            "kind": "answer",
                            "sql": sql,
                            "result": result,
                            "answer": narrative.answer,
                            "evidence": [*narrative.evidence, "Generated SQL result has not been independently verified against the business question."],
                            "caveat": narrative.caveat,
                            "next_step": narrative.next_step,
                            "schema_context": plan.schema_context,
                            "semantic_context": plan.semantic_context,
                        }

                        append_audit(
                            question,
                            plan.route,
                            sql,
                            len(result),
                            "success",
                        )

                except (GeminiNotConfiguredError, UnsafeSQLError) as exc:
                    append_audit(question, plan.route, sql, 0, "blocked")
                    st.session_state.last_ai_result = {
                        "question": question,
                        "route": plan.route,
                        "kind": "error",
                        "message": str(exc),
                    }
                except Exception as exc:
                    append_audit(question, plan.route, sql, 0, "error")
                    st.session_state.last_ai_result = {
                        "question": question,
                        "route": plan.route,
                        "kind": "error",
                        "message": str(exc),
                    }

        payload = st.session_state.last_ai_result

        if payload:
            if payload["kind"] == "route":
                st.info(
                    f"This question was classified as **{payload['route']}**. "
                    f"{payload['route_reason']} Open the matching deterministic "
                    "workspace from the sidebar."
                )

            elif payload["kind"] in {"error", "cannot_answer"}:
                st.warning(payload["message"])

            elif payload["kind"] == "answer":
                st.markdown(
                    f"""
<div class="answer-card">
  <div class="answer-label">ANALYSIS</div>
  <div class="answer-main">{html.escape(payload["answer"])}</div>
</div>
""",
                    unsafe_allow_html=True,
                )

                if payload["evidence"]:
                    st.markdown("**Evidence**")
                    for fact in payload["evidence"]:
                        st.write(f"• {fact}")

                if payload["caveat"]:
                    st.caption(f"Caveat: {payload['caveat']}")

                st.caption(f"Next analytical step: {payload['next_step']}")

                with st.expander("Generated SQL · audit view"):
                    st.code(payload["sql"], language="sql")

                with st.expander("Grounding context"):
                    st.code(
                        payload.get("schema_context", ""),
                        language="text",
                    )
                    st.code(
                        payload.get("semantic_context", ""),
                        language="text",
                    )

                result = payload["result"]
                st.dataframe(result, use_container_width=True)

                if len(result) > 1:
                    try:
                        st.plotly_chart(
                            auto_chart(result),
                            use_container_width=True,
                        )
                    except Exception:
                        pass

                result_col, save_col = st.columns([2, 1])

                with result_col:
                    st.download_button(
                        "Download result CSV",
                        result.to_csv(index=False).encode("utf-8"),
                        file_name="analysis_result.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

                with save_col:
                    if st.button(
                        "Save insight",
                        use_container_width=True,
                    ):
                        st.session_state.saved_insights.append(
                            {
                                "question": payload["question"],
                                "answer": payload["answer"],
                                "evidence": payload["evidence"],
                                "sql": payload["sql"],
                            }
                        )
                        st.toast("Insight saved")

    with right:
        render_robot(bool(tables))


# =============================================================================
# EXECUTIVE DASHBOARD
# =============================================================================

elif page == "Executive Dashboard":
    st.markdown("## Executive Dashboard")
    st.caption(
        "Deterministic KPIs and business views calculated directly from the loaded data."
    )

    if not tables:
        render_empty_state()
    else:
        table_name = st.selectbox(
            "Dataset table",
            list(tables),
            key="dashboard_table",
        )
        frame = tables[table_name].copy()

        profile = table_profile(frame)
        quality = data_health_score(frame)

        kpi_1, kpi_2, kpi_3, kpi_4 = st.columns(4)

        order_count = (
            int(frame["order_id"].nunique())
            if "order_id" in frame.columns
            else len(frame)
        )

        kpi_1.metric("Rows / Orders", f"{order_count:,}")
        kpi_2.metric("Columns", f"{profile['columns']:,}")
        kpi_3.metric("Data quality", f"{quality.score:.1f}/100")

        if "is_late" in frame.columns:
            late_rate = pd.to_numeric(frame["is_late"], errors="coerce").mean()
            kpi_4.metric("Late delivery", f"{late_rate:.1%}")
        elif "review_score" in frame.columns:
            avg_review = pd.to_numeric(
                frame["review_score"],
                errors="coerce",
            ).mean()
            kpi_4.metric("Avg review", f"{avg_review:.2f}")
        else:
            kpi_4.metric("Completeness", f"{quality.completeness:.1f}%")

        if "order_value" in frame.columns:
            total_value = pd.to_numeric(
                frame["order_value"],
                errors="coerce",
            ).sum()
            st.markdown(
                f"""
<div class="glass-card" style="margin-top:.6rem;">
  <div class="glass-title">Dataset value</div>
  <div style="font-size:1.7rem;font-weight:900;margin-top:.25rem;">
    {total_value:,.2f}
  </div>
  <div class="glass-muted">
    Sum of order_value in dataset currency units.
  </div>
</div>
""",
                unsafe_allow_html=True,
            )

        chart_left, chart_right = st.columns(2)

        with chart_left:
            if "order_purchase_timestamp" in frame.columns:
                dates = pd.to_datetime(
                    frame["order_purchase_timestamp"],
                    errors="coerce",
                )
                monthly = (
                    pd.DataFrame(
                        {
                            "date": dates,
                            "row": 1,
                        }
                    )
                    .dropna(subset=["date"])
                    .assign(month=lambda x: x["date"].dt.to_period("M").dt.to_timestamp())
                    .groupby("month", as_index=False)["row"]
                    .sum()
                    .rename(columns={"row": "orders"})
                )

                if not monthly.empty:
                    st.markdown("### Monthly order trend")
                    st.line_chart(
                        monthly.set_index("month")["orders"],
                        use_container_width=True,
                    )

        with chart_right:
            if {"customer_state", "is_late"}.issubset(frame.columns):
                state = (
                    frame.assign(
                        _late=pd.to_numeric(frame["is_late"], errors="coerce")
                    )
                    .groupby("customer_state", as_index=False)
                    .agg(
                        orders=("_late", "size"),
                        late_rate=("_late", "mean"),
                    )
                )
                state = state[state["orders"] >= 100]
                state = state.sort_values(
                    ["late_rate", "orders"],
                    ascending=[False, False],
                ).head(10)

                if not state.empty:
                    st.markdown("### Delivery-risk hotspots")
                    st.bar_chart(
                        state.set_index("customer_state")["late_rate"],
                        use_container_width=True,
                    )

        if {"is_late", "review_score"}.issubset(frame.columns):
            review_frame = frame[["is_late", "review_score"]].copy()
            review_frame["review_score"] = pd.to_numeric(
                review_frame["review_score"],
                errors="coerce",
            )
            review_frame = review_frame.dropna(subset=["review_score", "is_late"])
            review_frame["delivery_status"] = (
                review_frame["is_late"]
                .fillna(False)
                .astype(bool)
                .map({True: "Late", False: "On time"})
            )

            review_summary = (
                review_frame.groupby("delivery_status", as_index=False)
                .agg(
                    average_review=("review_score", "mean"),
                    observations=("review_score", "size"),
                )
            )

            st.markdown("### Review score by delivery status")
            st.dataframe(review_summary, use_container_width=True)


# =============================================================================
# DATA QUALITY
# =============================================================================

elif page == "Data Quality":
    st.markdown("## Data Quality")
    st.caption(
        "Completeness, duplicates, constant columns, cardinality and schema profiling."
    )

    if not tables:
        render_empty_state()
    else:
        reports = []

        for name, frame in tables.items():
            report = data_health_score(frame)
            reports.append(
                {
                    "table": name,
                    "rows": len(frame),
                    "columns": len(frame.columns),
                    "quality_score": report.score,
                    "completeness_pct": report.completeness,
                    "duplicate_row_pct": report.duplicate_row_pct,
                    "constant_column_pct": report.constant_column_pct,
                }
            )

        st.dataframe(pd.DataFrame(reports), use_container_width=True)

        st.caption(
            "Health score = 0.60×completeness + "
            "0.25×(100−duplicate%) + "
            "0.15×(100−constant-column%). "
            "This is a transparent project heuristic, not an industry standard."
        )

        selected = st.selectbox(
            "Profile table",
            list(tables),
            key="quality_table",
        )

        frame = tables[selected]
        st.dataframe(column_profile(frame), use_container_width=True)

        with st.expander("Full schema catalog"):
            st.dataframe(
                build_schema_catalog(tables),
                use_container_width=True,
            )


# =============================================================================
# SQL LAB
# =============================================================================

elif page == "SQL Lab":
    st.markdown("## SQL Lab")
    st.caption(
        "Manual SQL uses the same SQLGlot AST safety gate and table whitelist "
        "as AI-generated SQL."
    )

    if not tables:
        render_empty_state()
    else:
        default_table = next(iter(tables))
        query = st.text_area(
            "PostgreSQL SQL" if st.session_state.managed else "DuckDB SQL",
            value=f"SELECT * FROM {default_table} LIMIT 20",
            height=180,
        )

        run_col, safety_col = st.columns([1, 2])

        with run_col:
            run_sql = st.button(
                "Run SQL",
                type="primary",
                use_container_width=True,
            )

        with safety_col:
            if st.button(
                "Try safety demo: DROP TABLE",
                use_container_width=True,
            ):
                query = f"DROP TABLE {default_table}"
                try:
                    engine.execute(query)
                except Exception as exc:
                    st.error(f"Blocked by SQL safety layer: {exc}")
                    append_audit(
                        "SQL safety demo",
                        "sql",
                        query,
                        0,
                        "blocked",
                    )

        if run_sql:
            try:
                result = engine.execute(query)
                st.dataframe(result, use_container_width=True)
                append_audit(
                    "Manual SQL",
                    "sql",
                    query,
                    len(result),
                    "success",
                )
            except Exception as exc:
                st.error(str(exc))
                append_audit(
                    "Manual SQL",
                    "sql",
                    query,
                    0,
                    "blocked",
                )


# =============================================================================
# STATISTICS
# =============================================================================

elif page == "Statistics":
    st.markdown("## Statistics")
    st.caption(
        "Deterministic statistical analysis calculated in Python, not by the LLM."
    )

    if not tables:
        render_empty_state()
    else:
        table_name = st.selectbox(
            "Table",
            list(tables),
            key="stats_table",
        )
        frame = tables[table_name]
        numeric = frame.select_dtypes(include="number").columns.tolist()

        st.markdown("### Correlation")

        if len(numeric) >= 2:
            method = st.selectbox(
                "Correlation method",
                ["pearson", "spearman", "kendall"],
            )

            if st.button("Calculate correlation"):
                st.dataframe(
                    correlation_matrix(frame, method),
                    use_container_width=True,
                )
        else:
            st.info("At least two numeric columns are required.")

        st.markdown("### Welch two-sample t-test")

        if numeric:
            group_column = st.selectbox(
                "Group column",
                list(frame.columns),
                key="group_column",
            )
            value_column = st.selectbox(
                "Numeric outcome",
                numeric,
                key="value_column",
            )

            values = frame[group_column].dropna().unique().tolist()[:30]

            if len(values) >= 2:
                group_a = st.selectbox(
                    "Group A",
                    values,
                    key="group_a",
                )
                group_b = st.selectbox(
                    "Group B",
                    [value for value in values if value != group_a],
                    key="group_b",
                )

                if st.button("Run Welch t-test"):
                    result = welch_ttest(
                        frame.loc[
                            frame[group_column] == group_a,
                            value_column,
                        ],
                        frame.loc[
                            frame[group_column] == group_b,
                            value_column,
                        ],
                    )
                    st.json(result)
        else:
            st.info("No numeric outcome is available.")


# =============================================================================
# FORECASTING
# =============================================================================

elif page == "Forecasting":
    st.markdown("## Forecasting")
    st.caption(
        "Build a transparent exponential-smoothing baseline from an evenly spaced series."
    )

    if not tables:
        render_empty_state()
    else:
        table_name = st.selectbox(
            "Table",
            list(tables),
            key="forecast_table",
        )
        frame = tables[table_name].copy()

        date_candidates = likely_datetime_columns(frame)
        numeric_columns = frame.select_dtypes(include="number").columns.tolist()

        mode_options = ["Numeric series as-is"]
        if date_candidates:
            mode_options.insert(0, "Aggregate by date")

        mode = st.radio(
            "Forecast input",
            mode_options,
            horizontal=True,
        )

        series: pd.Series | None = None

        if mode == "Aggregate by date":
            date_column = st.selectbox(
                "Date column",
                date_candidates,
            )
            frequency_label = st.selectbox(
                "Aggregation frequency",
                ["Monthly", "Weekly", "Daily"],
            )
            frequency_map = {
                "Monthly": "MS",
                "Weekly": "W",
                "Daily": "D",
            }

            metric_options = ["Row count"] + numeric_columns
            metric = st.selectbox(
                "Metric",
                metric_options,
            )

            dates = pd.to_datetime(
                frame[date_column],
                errors="coerce",
            )
            working = frame.assign(_date=dates).dropna(subset=["_date"])

            if metric == "Row count":
                series = (
                    working.set_index("_date")
                    .resample(frequency_map[frequency_label])
                    .size()
                    .astype(float)
                )
            else:
                aggregation = st.selectbox(
                    "Numeric aggregation",
                    ["sum", "mean"],
                )
                numeric_values = pd.to_numeric(
                    working[metric],
                    errors="coerce",
                )
                working = working.assign(_metric=numeric_values)

                resampler = (
                    working.dropna(subset=["_metric"])
                    .set_index("_date")["_metric"]
                    .resample(frequency_map[frequency_label])
                )
                series = (
                    resampler.sum()
                    if aggregation == "sum"
                    else resampler.mean()
                )

        else:
            if numeric_columns:
                target = st.selectbox(
                    "Numeric series",
                    numeric_columns,
                )
                series = pd.to_numeric(
                    frame[target],
                    errors="coerce",
                ).dropna()
            else:
                st.info("This table contains no numeric series.")

        if series is not None and not series.empty:
            st.markdown("### Training series")
            st.line_chart(series, use_container_width=True)

            periods = st.number_input(
                "Forecast periods",
                min_value=1,
                max_value=60,
                value=6,
            )
            seasonality = st.number_input(
                "Seasonal period (0 = none)",
                min_value=0,
                max_value=52,
                value=0,
            )

            if st.button("Run forecast", type="primary"):
                try:
                    result = holt_winters_forecast(
                        series,
                        int(periods),
                        int(seasonality) or None,
                    )
                    st.dataframe(result, use_container_width=True)
                    st.line_chart(result, use_container_width=True)
                    st.caption(
                        "Displayed interval = forecast ± z×residual standard deviation. "
                        "It is an approximate residual band, not a calibrated "
                        "probabilistic forecast interval."
                    )
                except Exception as exc:
                    st.error(str(exc))


# =============================================================================
# EXPERIMENT
# =============================================================================

elif page == "Experiment":
    st.markdown("## Experiment Analysis")
    st.caption(
        "Two-proportion z-test with pooled SE for the null-hypothesis test "
        "and unpooled SE for the confidence interval."
    )

    left, right = st.columns(2)

    with left:
        st.markdown("### Control / A")
        n_a = st.number_input(
            "Control users",
            min_value=1,
            value=1000,
        )
        s_a = st.number_input(
            "Control conversions",
            min_value=0,
            value=100,
        )

    with right:
        st.markdown("### Variant / B")
        n_b = st.number_input(
            "Variant users",
            min_value=1,
            value=1000,
        )
        s_b = st.number_input(
            "Variant conversions",
            min_value=0,
            value=125,
        )

    if st.button("Run two-proportion z-test", type="primary"):
        try:
            st.json(
                two_proportion_ztest(
                    int(s_a),
                    int(n_a),
                    int(s_b),
                    int(n_b),
                )
            )
        except Exception as exc:
            st.error(str(exc))


# =============================================================================
# RUN HISTORY
# =============================================================================

elif page == "Run History":
    st.markdown("## Run History")
    st.caption(
        "Session-level audit trail of AI-generated and manual SQL executions."
    )

    if st.session_state.audit_events:
        history = pd.DataFrame(
            [event.__dict__ for event in st.session_state.audit_events]
        )
        st.dataframe(history, use_container_width=True)

        if st.button("Clear run history"):
            st.session_state.audit_events = []
            st.rerun()
    else:
        st.info("No queries have run in this session yet.")


# =============================================================================
# SAVED INSIGHTS
# =============================================================================

elif page == "Saved Insights":
    st.markdown("## Saved Insights")
    st.caption("Session-only analytical notes saved from the AI Copilot.")

    if not st.session_state.saved_insights:
        st.info("No insights have been saved yet.")
    else:
        for index, insight in enumerate(
            reversed(st.session_state.saved_insights),
            start=1,
        ):
            with st.expander(
                f"{index}. {insight['question']}",
                expanded=index == 1,
            ):
                st.write(insight["answer"])
                if insight["evidence"]:
                    st.markdown("**Evidence**")
                    for fact in insight["evidence"]:
                        st.write(f"• {fact}")
                st.code(insight["sql"], language="sql")


# =============================================================================
# SETTINGS
# =============================================================================

elif page == "Settings":
    st.markdown("## Settings")
    st.caption("Runtime configuration and model status.")

    has_key = bool(
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("AI provider", "Gemini API")
    c2.metric("Model", configured_model())
    c3.metric("API status", "Configured" if has_key else "Not configured")

    st.markdown("### Analytics controls")
    st.write(
        "• AI-generated SQL is visible before/with results.\n"
        "• SQLGlot validates the AST before DuckDB execution.\n"
        "• Only registered uploaded tables can be queried.\n"
        "• DDL/DML and external file/network scan patterns are blocked.\n"
        "• Statistical tests and forecasting run in deterministic Python code."
    )

    st.markdown("### Gemini key")
    st.code(
        "GEMINI_API_KEY=your_key_here\n"
        f"GEMINI_MODEL={configured_model()}",
        language="text",
    )
    st.caption(
        "Keep the key in your local .env/environment and do not commit it to GitHub."
    )

    