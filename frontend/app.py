"""Streamlit interactive analytics UI for TransitIQ (V2: Multi-Turn Chat, History & Caching)."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

from frontend.charts import build_forecast_figure, build_plotly_figure

DEFAULT_API_URL = os.getenv("TRANSITIQ_API_URL", "http://localhost:8000")

SAMPLE_QUESTIONS: list[str] = [
    "Which top 10 taxi zones have the highest pickup demand during evening peak?",
    "Compare average trip distance across all pickup boroughs.",
    "What is the hourly pickup count profile for yellow taxis ordered by hour of day?",
    "What is the average tip for credit card trips starting in Manhattan?",
    "How many taxi trips occurred on days with precipitation greater than 0.1 inches?",
    "How many taxi trips occurred in 2019?",
]


def _query_backend(
    api_url: str,
    question: str,
    conversation_id: str | None = None,
) -> dict[str, Any]:
    """Submit a natural-language question to the FastAPI POST /api/v1/query endpoint."""
    url = f"{api_url.rstrip('/')}/api/v1/query"
    with httpx.Client(timeout=httpx.Timeout(60.0)) as client:
        resp = client.post(
            url,
            json={"question": question, "conversation_id": conversation_id},
        )
        resp.raise_for_status()
        return dict(resp.json())


def _check_backend_health(api_url: str) -> dict[str, Any] | None:
    """Probe GET /api/v1/health on the FastAPI backend."""
    url = f"{api_url.rstrip('/')}/api/v1/health"
    try:
        with httpx.Client(timeout=httpx.Timeout(5.0)) as client:
            resp = client.get(url)
            if resp.status_code == 200:
                return dict(resp.json())
    except Exception:
        return None
    return None


def _fetch_recent_history(api_url: str, limit: int = 10) -> list[dict[str, Any]]:
    """Fetch recent query history from GET /api/v1/history (F-012)."""
    url = f"{api_url.rstrip('/')}/api/v1/history"
    try:
        with httpx.Client(timeout=httpx.Timeout(5.0)) as client:
            resp = client.get(url, params={"limit": limit})
            if resp.status_code == 200:
                return list(resp.json().get("items") or [])
    except Exception:
        return []
    return []


def main() -> None:
    """Render the TransitIQ Streamlit web application."""
    st.set_page_config(
        page_title="TransitIQ — Urban Mobility Intelligence",
        page_icon="🚕",
        layout="wide",
    )

    if "conversation_id" not in st.session_state:
        st.session_state["conversation_id"] = None
    if "chat_turns" not in st.session_state:
        st.session_state["chat_turns"] = []

    st.title("🚕 TransitIQ — Natural Language Urban Mobility Intelligence")
    st.caption(
        "Ask multi-turn analytical questions over NYC TLC Yellow & Green Taxi data (2023–2024) "
        "powered by Hybrid RAG, sqlglot AST Security Validation, Self-Correction, and DuckDB."
    )

    with st.sidebar:
        st.header("System Configuration")
        api_url = st.text_input("FastAPI Backend URL", value=DEFAULT_API_URL)
        health = _check_backend_health(api_url)
        if health and health.get("status") == "ok":
            st.success(
                f"Backend Connected | `fact_trips`: {health.get('fact_trips_count', 0):,} rows"
            )
        else:
            st.warning(
                "Backend unreachable. Start the API with "
                "`uvicorn backend.api.main:app --port 8000`."
            )

        if st.button("New Conversation", use_container_width=True):
            st.session_state["conversation_id"] = None
            st.session_state["chat_turns"] = []
            st.rerun()

        if st.session_state["conversation_id"]:
            st.caption(f"Active Session: `{st.session_state['conversation_id']}`")

        st.divider()
        st.subheader("Sample Questions")
        for idx, sample in enumerate(SAMPLE_QUESTIONS):
            if st.button(sample, key=f"sample_{idx}", use_container_width=True):
                st.session_state["question_input"] = sample

        recent_items = _fetch_recent_history(api_url, limit=8)
        if recent_items:
            st.divider()
            st.subheader("Recent Queries (History)")
            for idx, item in enumerate(recent_items):
                icon = "✓" if item.get("status") == "ok" else "•"
                label = f"{icon} {item.get('original_question', '')[:50]}"
                if st.button(label, key=f"hist_{idx}", use_container_width=True):
                    st.session_state["question_input"] = item.get("rewritten_question") or item.get(
                        "original_question", ""
                    )

    question = st.text_input(
        "Ask a question (or follow-up like 'What about Brooklyn?' / 'Only for green taxis'):",
        key="question_input",
        placeholder="e.g., Which zones had the highest demand during evening peak?",
    )

    run_clicked = st.button("Run Analysis", type="primary")
    if run_clicked and question.strip():
        with st.spinner("Generating, validating, and executing DuckDB SQL..."):
            try:
                data = _query_backend(
                    api_url,
                    question.strip(),
                    conversation_id=st.session_state["conversation_id"],
                )
            except httpx.HTTPStatusError as exc:
                st.error(f"API error ({exc.response.status_code}): {exc.response.text}")
                return
            except Exception as exc:
                st.error(f"Could not reach TransitIQ API at {api_url}: {exc}")
                return

        if data.get("conversation_id"):
            st.session_state["conversation_id"] = data["conversation_id"]

        status = data.get("status", "error")

        if data.get("rewritten_question"):
            st.info(f"**Rewritten Follow-Up:** {data['rewritten_question']}")

        if status == "refused":
            reason = data.get("refusal_reason") or data.get("explanation")
            st.warning(f"**Request Refused:** {reason}")
            return

        if status == "clarification_needed":
            st.info(
                f"**Clarification Needed:** "
                f"{data.get('clarification_question') or data.get('explanation')}"
            )
            return

        if status == "error":
            st.error(f"**Execution Error:** {data.get('error') or data.get('explanation')}")
            if data.get("sql"):
                with st.expander("Inspect Last Generated SQL"):
                    st.code(data["sql"], language="sql")
            return

        # Status == "ok"
        st.subheader("Insight")
        if data.get("cache_hit"):
            st.caption("⚡ Served from Semantic/Exact Query Cache")
        st.markdown(data.get("explanation", ""))

        assumptions = data.get("assumptions") or []
        if assumptions:
            st.caption(
                f"**As-Of Date:** `{data.get('as_of_date')}` | "
                f"**Assumptions:** " + " • ".join(assumptions)
            )

        viz = data.get("visualization")
        columns = data.get("columns") or []
        rows = data.get("rows") or []

        if viz and viz.get("type") == "metric":
            st.metric(
                label=str(viz.get("metric_label") or "Result"),
                value=str(viz.get("metric_value")),
            )
        else:
            fig = build_plotly_figure(viz, columns, rows)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)

        if data.get("truncated"):
            st.warning("Results were truncated at the safety limit of 1,000 rows.")

        if columns and rows:
            st.subheader(f"Result Table ({data.get('row_count', len(rows)):,} rows)")
            table_records = [dict(zip(columns, r, strict=False)) for r in rows]
            st.dataframe(table_records, use_container_width=True)

        with st.expander("SQL Query & Execution Telemetry"):
            st.code(data.get("sql") or "", language="sql")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Request ID", str(data.get("request_id", "-")))
            col2.metric("DuckDB Exec (ms)", f"{data.get('execution_time_ms', 0.0):.2f}")
            col3.metric("Total Latency (ms)", f"{data.get('total_latency_ms', 0.0):.2f}")
            col4.metric("Self-Correction Retries", str(data.get("correction_attempts", 0)))

    st.divider()
    with st.expander("📈 Hourly Zone Demand Forecasting (V2 — LightGBM)"):
        fc1, fc2, fc3 = st.columns(3)
        fc_zone = fc1.number_input("Taxi Zone ID", min_value=1, max_value=265, value=132)
        fc_origin = fc2.text_input("Forecast Origin (ISO-8601)", value="2024-12-31T00:00:00")
        fc_horizon = fc3.slider("Horizon (Hours)", min_value=6, max_value=72, value=24)
        if st.button("Generate Demand Forecast"):
            try:
                url = f"{api_url.rstrip('/')}/api/v1/forecast"
                with httpx.Client(timeout=httpx.Timeout(30.0)) as client:
                    f_resp = client.post(
                        url,
                        json={
                            "zone_id": int(fc_zone),
                            "origin": fc_origin,
                            "horizon_hours": int(fc_horizon),
                        },
                    )
                    f_resp.raise_for_status()
                    f_data = f_resp.json()
                f_fig = build_forecast_figure(
                    predictions=f_data.get("predictions") or [],
                    zone_id=int(fc_zone),
                    model_name=str(f_data.get("model_name") or "LightGBM"),
                )
                if f_fig is not None:
                    st.plotly_chart(f_fig, use_container_width=True)
            except Exception as exc:
                st.error(f"Forecast request failed: {exc}")


if __name__ == "__main__":
    main()
