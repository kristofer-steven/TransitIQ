"""Unit and adversarial security tests for the sqlglot AST SQL Validator and Baseline Pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from data.preprocessing.build_duckdb import build_star_schema
from tests.test_data_quality import _create_mini_raw_environment
from text_to_sql.generation.llm_adapter import MockLLMAdapter
from text_to_sql.generation.schemas import GeneratedSQLPayload
from text_to_sql.pipeline import BaselineTextToSQLPipeline
from text_to_sql.validation.sql_validator import SQLValidator


@pytest.fixture(scope="module")
def validator() -> SQLValidator:
    """Return a shared SQLValidator instance backed by catalog.yaml."""
    return SQLValidator()


def test_valid_analytical_queries(validator: SQLValidator) -> None:
    """Verify valid DuckDB SELECT, JOIN, CTE, and date/time queries pass validation."""
    queries = [
        (
            "SELECT z.zone, COUNT(*) AS trip_count "
            "FROM fact_trips t "
            "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
            "WHERE EXTRACT(HOUR FROM t.pickup_datetime) BETWEEN 17 AND 20 "
            "GROUP BY z.zone "
            "ORDER BY trip_count DESC "
            "LIMIT 20"
        ),
        (
            "WITH hourly AS ("
            "  SELECT zone_id, SUM(pickups) AS total_pickups "
            "  FROM agg_zone_hourly_demand "
            "  GROUP BY zone_id"
            ") "
            "SELECT z.borough, SUM(h.total_pickups) AS borough_pickups "
            "FROM hourly h "
            "JOIN dim_zone z ON h.zone_id = z.zone_id "
            "GROUP BY z.borough"
        ),
        (
            "SELECT d.is_weekend, AVG(t.tip_amount) AS avg_tip "
            "FROM fact_trips t "
            "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
            "WHERE t.payment_type_id = 1 "
            "GROUP BY d.is_weekend"
        ),
    ]

    for sql in queries:
        res = validator.validate(sql)
        assert res.is_valid is True, f"Expected valid SQL, got errors: {res.errors}"
        assert res.validated_sql is not None
        assert "LIMIT" in res.validated_sql.upper()


@pytest.mark.parametrize(
    "adversarial_sql",
    [
        "",
        "   ",
        "SELECT * FROM fact_trips; DROP TABLE fact_trips;",
        "SELECT 1; SELECT 2;",
        "DROP TABLE fact_trips",
        "DELETE FROM fact_trips WHERE trip_id = 1",
        "UPDATE fact_trips SET fare_amount = 0",
        "INSERT INTO dim_vendor VALUES (99, 'Hacker')",
        "CREATE TABLE hacked AS SELECT * FROM fact_trips",
        "ALTER TABLE fact_trips DROP COLUMN fare_amount",
        "COPY fact_trips TO 'exfiltrated.parquet'",
        "ATTACH 'other.db' AS other",
        "PRAGMA database_list",
        "INSTALL httpfs",
        "LOAD httpfs",
        "SET enable_external_access = true",
        "SELECT * FROM read_parquet('data/raw/yellow/yellow_tripdata_2024-01.parquet')",
        "SELECT * FROM parquet_scan('secret.parquet')",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT * FROM read_json('config.json')",
        "SELECT * FROM glob('*')",
        "SELECT current_setting('memory_limit') FROM fact_trips",
        "SELECT * FROM duckdb_settings()",
    ],
)
def test_adversarial_security_suite(validator: SQLValidator, adversarial_sql: str) -> None:
    """Ensure all destructive, multi-statement, and file/network payloads are blocked (§16 PRD)."""
    res = validator.validate(adversarial_sql)
    assert res.is_valid is False, f"Adversarial SQL was not blocked: {adversarial_sql}"
    assert res.validated_sql is None
    assert len(res.errors) > 0


def test_hallucinated_tables_and_columns_rejected(validator: SQLValidator) -> None:
    """Ensure references to non-existent tables or columns are caught with descriptive errors."""
    bad_table = validator.validate("SELECT * FROM fact_drivers")
    assert bad_table.is_valid is False
    assert any("fact_drivers" in err for err in bad_table.errors)

    bad_qualified_col = validator.validate("SELECT t.pickup_area FROM fact_trips t")
    assert bad_qualified_col.is_valid is False
    assert any("pickup_area" in err for err in bad_qualified_col.errors)

    bad_unqualified_col = validator.validate("SELECT driver_license_id FROM fact_trips")
    assert bad_unqualified_col.is_valid is False
    assert any("driver_license_id" in err for err in bad_unqualified_col.errors)

    bad_alias = validator.validate("SELECT x.trip_id FROM fact_trips t")
    assert bad_alias.is_valid is False
    assert any("Unknown table or alias 'x'" in err for err in bad_alias.errors)


def test_cartesian_join_and_limit_clamping(validator: SQLValidator) -> None:
    """Verify CROSS JOIN is blocked and missing/excessive LIMIT is clamped to 1,000."""
    cross = validator.validate("SELECT * FROM fact_trips CROSS JOIN dim_zone")
    assert cross.is_valid is False
    assert any("Cartesian" in err for err in cross.errors)

    no_limit = validator.validate("SELECT trip_id, fare_amount FROM fact_trips")
    assert no_limit.is_valid is True
    assert no_limit.limit_applied == 1000
    assert no_limit.validated_sql is not None
    assert "LIMIT 1000" in no_limit.validated_sql.upper()

    excessive_limit = validator.validate("SELECT trip_id FROM fact_trips LIMIT 50000")
    assert excessive_limit.is_valid is True
    assert excessive_limit.limit_applied == 1000
    assert excessive_limit.validated_sql is not None
    assert "LIMIT 1000" in excessive_limit.validated_sql.upper()

    small_limit = validator.validate("SELECT trip_id FROM fact_trips LIMIT 10")
    assert small_limit.is_valid is True
    assert small_limit.limit_applied == 10


def test_baseline_pipeline_end_to_end(tmp_path: Path) -> None:
    """Verify BaselineTextToSQLPipeline handles answerable, out-of-range, and invalid queries."""
    cfg = _create_mini_raw_environment(tmp_path)
    build_star_schema(cfg=cfg)

    mock_adapter = MockLLMAdapter(
        responses={
            "highest demand": GeneratedSQLPayload(
                status="ok",
                sql=(
                    "SELECT z.zone, COUNT(*) AS trip_count "
                    "FROM fact_trips t "
                    "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                    "GROUP BY z.zone "
                    "ORDER BY trip_count DESC "
                    "LIMIT 5"
                ),
                referenced_tables=["fact_trips", "dim_zone"],
                referenced_columns=["fact_trips.pickup_zone_id", "dim_zone.zone"],
                assumptions=["demand = COUNT(*) of trips by pickup"],
            ),
            "driver earned the most": GeneratedSQLPayload(
                status="refused",
                refusal_reason="Individual driver identity and earnings are not in the dataset.",
            ),
            "hallucinated column test": GeneratedSQLPayload(
                status="ok",
                sql="SELECT t.non_existent_column FROM fact_trips t",
                referenced_tables=["fact_trips"],
            ),
        }
    )

    pipeline = BaselineTextToSQLPipeline(
        llm_adapter=mock_adapter,
        db_path=cfg.duckdb_path,
    )

    # 1. Valid analytical question with relative date resolution
    ok_res = pipeline.run("Which zones had the highest demand last Friday?")
    assert ok_res.status == "ok"
    assert ok_res.row_count == 2
    assert any("2024-12-27" in a for a in ok_res.assumptions)
    assert ok_res.llm_metadata is not None

    # 2. Refused question from LLM (missing data)
    refused_res = pipeline.run("Which driver earned the most?")
    assert refused_res.status == "refused"
    assert refused_res.refusal_reason is not None

    # 3. Deterministic pre-check refusal for out-of-range year (2019)
    year_refused = pipeline.run("How many taxi trips occurred in 2019?")
    assert year_refused.status == "refused"
    assert year_refused.refusal_reason is not None
    assert "2019" in year_refused.refusal_reason

    # 4. Hallucinated column caught by SQLValidator before touching DuckDB
    err_res = pipeline.run("Run hallucinated column test")
    assert err_res.status == "error"
    assert len(err_res.validation_errors) > 0
