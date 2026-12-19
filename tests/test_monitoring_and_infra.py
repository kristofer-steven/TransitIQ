"""Unit tests for Prometheus metrics, PostgreSQL store routing, and cloud/monitoring IaC."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.memory.conversation_store import SQLiteConversationStore
from backend.observability.metrics import TransitIQMetrics
from backend.observability.postgres_store import (
    create_conversation_store,
    create_trace_store,
    is_postgres_url,
)
from backend.observability.trace_store import SQLiteTraceStore

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_prometheus_metrics_recording_and_endpoint(tmp_path: Path) -> None:
    metrics = TransitIQMetrics()
    metrics.record_pipeline_query(
        status="ok",
        experiment_mode="E",
        total_latency_ms=1250.0,
        execution_time_ms=42.5,
        correction_attempts=1,
        validation_failed=False,
        provider="gemini",
        model="gemini-3.1-flash-lite",
        prompt_tokens=600,
        completion_tokens=120,
        estimated_cost_usd=0.000081,
    )
    metrics.record_cache_hit(
        tier="exact",
        status="ok",
        experiment_mode="E",
        total_latency_ms=8.0,
    )
    payload, content_type = metrics.render_prometheus()
    text = payload.decode("utf-8")
    assert "text/plain" in content_type
    assert "transitiq_queries_total" in text
    assert "transitiq_query_latency_seconds" in text
    assert "transitiq_duckdb_exec_seconds" in text
    assert "transitiq_llm_tokens_total" in text
    assert "transitiq_llm_cost_usd_total" in text
    assert "transitiq_self_correction_retries_total" in text
    assert 'transitiq_cache_hits_total{tier="exact"} 1.0' in text

    # Test live FastAPI GET /metrics endpoint
    app = create_app(
        db_path=tmp_path / "missing.duckdb",
        trace_store=SQLiteTraceStore(tmp_path / "traces.sqlite"),
        conversation_store=SQLiteConversationStore(tmp_path / "conv.sqlite"),
    )
    client = TestClient(app)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "transitiq_queries_total" in resp.text


def test_postgres_store_routing_and_sqlite_fallback(tmp_path: Path, monkeypatch) -> None:
    assert is_postgres_url("postgresql://user:pass@localhost:5432/transitiq") is True
    assert is_postgres_url("postgres://user:pass@rds.amazonaws.com:5432/transitiq") is True
    assert is_postgres_url("sqlite:///data/traces.sqlite") is False
    assert is_postgres_url(None) is False

    monkeypatch.delenv("DATABASE_URL", raising=False)
    t_store = create_trace_store(sqlite_path=tmp_path / "traces.sqlite")
    c_store = create_conversation_store(sqlite_path=tmp_path / "conv.sqlite")
    assert isinstance(t_store, SQLiteTraceStore)
    assert isinstance(c_store, SQLiteConversationStore)


def test_grafana_and_prometheus_configs_valid() -> None:
    prom_cfg = yaml.safe_load(
        (REPO_ROOT / "infrastructure" / "monitoring" / "prometheus.yml").read_text(encoding="utf-8")
    )
    assert prom_cfg["scrape_configs"][0]["job_name"] == "transitiq-api"
    assert prom_cfg["scrape_configs"][0]["metrics_path"] == "/metrics"

    compose_cfg = yaml.safe_load(
        (REPO_ROOT / "docker-compose.monitoring.yml").read_text(encoding="utf-8")
    )
    assert {"postgres", "prometheus", "grafana", "api"}.issubset(compose_cfg["services"].keys())

    dash = json.loads(
        (
            REPO_ROOT
            / "infrastructure"
            / "monitoring"
            / "grafana"
            / "dashboards"
            / "transitiq_overview.json"
        ).read_text(encoding="utf-8")
    )
    assert dash["uid"] == "transitiq-overview"
    assert len(dash["panels"]) >= 6


def test_aws_terraform_iac_contains_required_resources() -> None:
    main_tf = (REPO_ROOT / "infrastructure" / "aws" / "main.tf").read_text(encoding="utf-8")
    vars_tf = (REPO_ROOT / "infrastructure" / "aws" / "variables.tf").read_text(encoding="utf-8")

    for required_resource in (
        'resource "aws_s3_bucket" "lakehouse"',
        'resource "aws_ecr_repository" "app"',
        'resource "aws_secretsmanager_secret" "api_secrets"',
        'resource "aws_ecs_cluster" "main"',
        'resource "aws_ecs_task_definition" "transitiq"',
        'resource "aws_budgets_budget" "monthly_spend_cap"',
        "/api/v1/health",
    ):
        assert required_resource in main_tf

    assert 'variable "monthly_budget_limit_usd"' in vars_tf
