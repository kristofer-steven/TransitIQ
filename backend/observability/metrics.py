"""Prometheus metrics exporter for TransitIQ FastAPI observability (§14 & §17 PRD)."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)


class TransitIQMetrics:
    """Encapsulated Prometheus metric suite bound to an isolated CollectorRegistry."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.queries_total = Counter(
            "transitiq_queries_total",
            "Total TransitIQ natural-language queries processed",
            labelnames=("status", "experiment_mode"),
            registry=self.registry,
        )
        self.query_latency_seconds = Histogram(
            "transitiq_query_latency_seconds",
            "End-to-end TransitIQ query latency in seconds",
            buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 7.5, 10.0, 20.0),
            registry=self.registry,
        )
        self.duckdb_exec_seconds = Histogram(
            "transitiq_duckdb_exec_seconds",
            "DuckDB SQL execution duration in seconds",
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
            registry=self.registry,
        )
        self.llm_tokens_total = Counter(
            "transitiq_llm_tokens_total",
            "Total LLM tokens consumed by provider, model, and token type",
            labelnames=("provider", "model", "token_type"),
            registry=self.registry,
        )
        self.llm_cost_usd_total = Counter(
            "transitiq_llm_cost_usd_total",
            "Cumulative estimated LLM API cost in USD",
            labelnames=("provider", "model"),
            registry=self.registry,
        )
        self.sql_validation_failures_total = Counter(
            "transitiq_sql_validation_failures_total",
            "Total SQL queries rejected by AST / allowlist / safety guardrails",
            registry=self.registry,
        )
        self.self_correction_retries_total = Counter(
            "transitiq_self_correction_retries_total",
            "Total bounded self-correction retry attempts executed",
            registry=self.registry,
        )
        self.cache_hits_total = Counter(
            "transitiq_cache_hits_total",
            "Total query cache hits partitioned by cache tier (exact vs semantic)",
            labelnames=("tier",),
            registry=self.registry,
        )

    def record_cache_hit(
        self,
        *,
        tier: str,
        status: str,
        experiment_mode: str,
        total_latency_ms: float,
    ) -> None:
        """Record Prometheus telemetry for a cached query response."""
        self.cache_hits_total.labels(tier=tier).inc()
        self.queries_total.labels(status=status, experiment_mode=experiment_mode).inc()
        self.query_latency_seconds.observe(max(total_latency_ms / 1000.0, 0.0))

    def record_pipeline_query(
        self,
        *,
        status: str,
        experiment_mode: str,
        total_latency_ms: float,
        execution_time_ms: float,
        correction_attempts: int,
        validation_failed: bool,
        provider: str | None = None,
        model: str | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
    ) -> None:
        """Record Prometheus telemetry for a live Text-to-SQL pipeline execution."""
        self.queries_total.labels(status=status, experiment_mode=experiment_mode).inc()
        self.query_latency_seconds.observe(max(total_latency_ms / 1000.0, 0.0))
        if execution_time_ms > 0:
            self.duckdb_exec_seconds.observe(execution_time_ms / 1000.0)
        if validation_failed:
            self.sql_validation_failures_total.inc()
        if correction_attempts > 0:
            self.self_correction_retries_total.inc(correction_attempts)
        if provider and model:
            if prompt_tokens > 0:
                self.llm_tokens_total.labels(
                    provider=provider, model=model, token_type="prompt"
                ).inc(prompt_tokens)
            if completion_tokens > 0:
                self.llm_tokens_total.labels(
                    provider=provider, model=model, token_type="completion"
                ).inc(completion_tokens)
            if estimated_cost_usd > 0:
                self.llm_cost_usd_total.labels(provider=provider, model=model).inc(
                    estimated_cost_usd
                )

    def render_prometheus(self) -> tuple[bytes, str]:
        """Serialize all registered metrics into Prometheus text exposition format."""
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
