"""Deterministic generator for Benchmark v2 (1,000+ questions split by template, §11.1)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from evaluation.benchmark.generate_v0 import (
    AIRPORT_ZONES,
    BOROUGHS,
    DISTANCE_THRESHOLDS,
    FARE_THRESHOLDS,
    HOURS_OF_DAY,
    POPULAR_ZONES,
    SERVICES,
    TOP_N_VALUES,
    verify_gold_sql_against_duckdb,
)
from evaluation.benchmark.generate_v1 import MONTH_NUMS_AND_NAMES, build_benchmark_v1
from evaluation.benchmark.schemas import (
    BenchmarkDataset,
    BenchmarkItem,
    DifficultyLevel,
    SplitName,
    save_benchmark_dataset,
)
from text_to_sql.validation.sql_validator import SQLValidator

logger = logging.getLogger(__name__)

DEFAULT_BENCHMARK_V2_DIR = Path(__file__).resolve().parent / "v2"


def _make_v2_extension_answerable(start_index: int) -> list[BenchmarkItem]:
    """Generate ~400 additional complex analytical items across 30 new templates (t_061..t_090)."""
    raw_items: list[dict[str, object]] = []

    def _add(
        template_id: str,
        split: SplitName,
        difficulty: DifficultyLevel,
        question: str,
        gold_sql: str,
        expected_tables: list[str],
        expected_columns: list[str],
        order_matters: bool = False,
        tags: list[str] | None = None,
    ) -> None:
        raw_items.append(
            {
                "template_id": template_id,
                "split": split,
                "difficulty": difficulty,
                "question": question,
                "gold_sql": gold_sql,
                "expected_tables": expected_tables,
                "expected_columns": expected_columns,
                "order_matters": order_matters,
                "tags": tags or ["aggregation"],
            }
        )

    # =========================================================================
    # FEW-SHOT EXTENSION TEMPLATES (t_061 .. t_068) -> ~95 items
    # =========================================================================

    # t_061: Multi-join borough x weekday/weekend revenue (10 items)
    for borough in BOROUGHS:
        for is_wknd, label in ((False, "weekdays"), (True, "weekends")):
            _add(
                "t_061",
                "few_shot",
                "hard",
                f"What is the total taxi revenue for pickups in {borough} on {label}?",
                (
                    "SELECT SUM(t.total_amount) AS revenue "
                    "FROM fact_trips t "
                    "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                    "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                    f"WHERE z.borough = '{borough}' AND d.is_weekend = {str(is_wknd).upper()}"
                ),
                ["fact_trips", "dim_zone", "dim_date"],
                [
                    "fact_trips.total_amount",
                    "fact_trips.pickup_zone_id",
                    "fact_trips.pickup_datetime",
                    "dim_zone.borough",
                    "dim_date.is_weekend",
                ],
                tags=["join", "time", "glossary"],
            )

    # t_062: Monthly average trip duration & fare (24 items)
    for m_num, m_name in MONTH_NUMS_AND_NAMES:
        _add(
            "t_062",
            "few_shot",
            "medium",
            f"What was the average trip duration in minutes during {m_name}?",
            (
                "SELECT AVG(t.trip_duration_min) AS avg_duration "
                "FROM fact_trips t "
                "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                f"WHERE d.month = {m_num}"
            ),
            ["fact_trips", "dim_date"],
            ["fact_trips.trip_duration_min", "fact_trips.pickup_datetime", "dim_date.month"],
            tags=["join", "time", "glossary"],
        )
        _add(
            "t_062",
            "few_shot",
            "medium",
            f"What was the average trip distance in miles during {m_name}?",
            (
                "SELECT AVG(t.trip_distance_mi) AS avg_distance "
                "FROM fact_trips t "
                "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                f"WHERE d.month = {m_num}"
            ),
            ["fact_trips", "dim_date"],
            ["fact_trips.trip_distance_mi", "fact_trips.pickup_datetime", "dim_date.month"],
            tags=["join", "time"],
        )

    # t_063: Popular zone night pickups & average duration (16 items)
    for _zid, zone_name in POPULAR_ZONES:
        _add(
            "t_063",
            "few_shot",
            "medium",
            f"How many nighttime trips started in {zone_name}?",
            (
                "SELECT COUNT(*) AS night_trips "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                f"WHERE z.zone = '{zone_name}' "
                "AND EXTRACT(HOUR FROM t.pickup_datetime) IN (22, 23, 0, 1, 2, 3, 4, 5)"
            ),
            ["fact_trips", "dim_zone"],
            ["fact_trips.pickup_zone_id", "fact_trips.pickup_datetime", "dim_zone.zone"],
            tags=["join", "time", "glossary"],
        )
        _add(
            "t_063",
            "few_shot",
            "medium",
            f"What is the average trip duration for pickups in {zone_name}?",
            (
                "SELECT AVG(t.trip_duration_min) AS avg_duration "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                f"WHERE z.zone = '{zone_name}'"
            ),
            ["fact_trips", "dim_zone"],
            ["fact_trips.trip_duration_min", "fact_trips.pickup_zone_id", "dim_zone.zone"],
            tags=["join", "glossary"],
        )

    # t_064: Hourly demand summary average distance by zone (8 items)
    for zid, zone_name in POPULAR_ZONES:
        _add(
            "t_064",
            "few_shot",
            "medium",
            f"Using the hourly demand table, what is the average trip distance in {zone_name}?",
            (
                "SELECT AVG(avg_distance_mi) AS mean_hourly_distance "
                "FROM agg_zone_hourly_demand "
                f"WHERE zone_id = {zid}"
            ),
            ["agg_zone_hourly_demand"],
            ["agg_zone_hourly_demand.zone_id", "agg_zone_hourly_demand.avg_distance_mi"],
            tags=["pre_aggregated", "aggregation"],
        )

    # t_065: Payment method average tip & fare by service (12 items)
    for svc in SERVICES:
        for pay_name in ("Credit card", "Cash", "No charge"):
            _add(
                "t_065",
                "few_shot",
                "medium",
                f"How many {svc} taxi trips were paid using '{pay_name}'?",
                (
                    "SELECT COUNT(*) AS trip_count "
                    "FROM fact_trips t "
                    "JOIN dim_payment_type p ON t.payment_type_id = p.payment_type_id "
                    f"WHERE t.service_type = '{svc}' AND p.payment_type = '{pay_name}'"
                ),
                ["fact_trips", "dim_payment_type"],
                [
                    "fact_trips.service_type",
                    "fact_trips.payment_type_id",
                    "dim_payment_type.payment_type",
                ],
                tags=["join", "filter"],
            )
            _add(
                "t_065",
                "few_shot",
                "medium",
                f"What is the average fare for {svc} taxi trips paid via '{pay_name}'?",
                (
                    "SELECT AVG(t.fare_amount) AS avg_fare "
                    "FROM fact_trips t "
                    "JOIN dim_payment_type p ON t.payment_type_id = p.payment_type_id "
                    f"WHERE t.service_type = '{svc}' AND p.payment_type = '{pay_name}'"
                ),
                ["fact_trips", "dim_payment_type"],
                [
                    "fact_trips.fare_amount",
                    "fact_trips.service_type",
                    "fact_trips.payment_type_id",
                    "dim_payment_type.payment_type",
                ],
                tags=["join", "filter", "glossary"],
            )

    # t_066: Congestion surcharge by borough & service (10 items)
    for borough in BOROUGHS:
        for svc in SERVICES:
            _add(
                "t_066",
                "few_shot",
                "medium",
                f"What is the total congestion surcharge for {svc} taxi pickups in {borough}?",
                (
                    "SELECT SUM(t.congestion_surcharge) AS total_congestion "
                    "FROM fact_trips t "
                    "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                    f"WHERE t.service_type = '{svc}' AND z.borough = '{borough}'"
                ),
                ["fact_trips", "dim_zone"],
                [
                    "fact_trips.congestion_surcharge",
                    "fact_trips.service_type",
                    "fact_trips.pickup_zone_id",
                    "dim_zone.borough",
                ],
                tags=["join", "filter"],
            )

    # t_067: Airport dropoff volume & average duration by service (6 items)
    for zid, airport_name in AIRPORT_ZONES:
        for svc in SERVICES:
            _add(
                "t_067",
                "few_shot",
                "medium",
                f"How many {svc} taxi trips dropped off passengers at {airport_name}?",
                (
                    "SELECT COUNT(*) AS dropoffs "
                    "FROM fact_trips "
                    f"WHERE service_type = '{svc}' AND dropoff_zone_id = {zid}"
                ),
                ["fact_trips"],
                ["fact_trips.service_type", "fact_trips.dropoff_zone_id"],
                tags=["filter", "airport"],
            )

    # t_068: Hourly weather correlation — average tip on rainy vs dry days by borough (10 items)
    for borough in BOROUGHS:
        for is_rainy, cond_sql, label in (
            (True, "w.precip_in > 0", "rainy"),
            (False, "w.precip_in = 0", "dry"),
        ):
            _ = is_rainy
            _add(
                "t_068",
                "few_shot",
                "hard",
                f"What is the average credit card tip in {borough} on {label} days?",
                (
                    "SELECT AVG(t.tip_amount) AS avg_tip "
                    "FROM fact_trips t "
                    "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                    "JOIN weather_daily w ON CAST(t.pickup_datetime AS DATE) = w.date "
                    f"WHERE t.payment_type_id = 1 AND z.borough = '{borough}' AND {cond_sql}"
                ),
                ["fact_trips", "dim_zone", "weather_daily"],
                [
                    "fact_trips.tip_amount",
                    "fact_trips.payment_type_id",
                    "fact_trips.pickup_zone_id",
                    "fact_trips.pickup_datetime",
                    "dim_zone.borough",
                    "weather_daily.precip_in",
                ],
                tags=["join", "weather", "glossary"],
            )

    # =========================================================================
    # DEV EXTENSION TEMPLATES (t_069 .. t_076) -> ~95 items
    # =========================================================================

    # t_069: Multi-join borough x weekday/weekend average tip rate (10 items)
    for borough in BOROUGHS:
        for is_wknd, label in ((False, "weekdays"), (True, "weekends")):
            _add(
                "t_069",
                "dev",
                "hard",
                f"What is the average tip rate for pickups in {borough} on {label}?",
                (
                    "SELECT AVG(t.tip_amount / t.fare_amount) AS avg_tip_rate "
                    "FROM fact_trips t "
                    "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                    "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                    f"WHERE t.payment_type_id = 1 AND t.fare_amount > 0 "
                    f"AND z.borough = '{borough}' AND d.is_weekend = {str(is_wknd).upper()}"
                ),
                ["fact_trips", "dim_zone", "dim_date"],
                [
                    "fact_trips.tip_amount",
                    "fact_trips.fare_amount",
                    "fact_trips.payment_type_id",
                    "fact_trips.pickup_zone_id",
                    "fact_trips.pickup_datetime",
                    "dim_zone.borough",
                    "dim_date.is_weekend",
                ],
                tags=["join", "ratio", "time", "glossary"],
            )

    # t_070: Monthly credit card tip & tolls (24 items)
    for m_num, m_name in MONTH_NUMS_AND_NAMES:
        _add(
            "t_070",
            "dev",
            "medium",
            f"What was the average credit card tip during {m_name}?",
            (
                "SELECT AVG(t.tip_amount) AS avg_tip "
                "FROM fact_trips t "
                "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                f"WHERE t.payment_type_id = 1 AND d.month = {m_num}"
            ),
            ["fact_trips", "dim_date"],
            [
                "fact_trips.tip_amount",
                "fact_trips.payment_type_id",
                "fact_trips.pickup_datetime",
                "dim_date.month",
            ],
            tags=["join", "time", "glossary"],
        )
        _add(
            "t_070",
            "dev",
            "medium",
            f"What was the total tolls amount collected during {m_name}?",
            (
                "SELECT SUM(t.tolls_amount) AS total_tolls "
                "FROM fact_trips t "
                "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                f"WHERE d.month = {m_num}"
            ),
            ["fact_trips", "dim_date"],
            ["fact_trips.tolls_amount", "fact_trips.pickup_datetime", "dim_date.month"],
            tags=["join", "time"],
        )

    # t_071: Specific hour average distance & duration (16 items)
    for hr in HOURS_OF_DAY:
        _add(
            "t_071",
            "dev",
            "easy",
            f"What is the average trip distance for trips starting at hour {hr}?",
            (
                "SELECT AVG(trip_distance_mi) AS avg_distance "
                "FROM fact_trips "
                f"WHERE EXTRACT(HOUR FROM pickup_datetime) = {hr}"
            ),
            ["fact_trips"],
            ["fact_trips.trip_distance_mi", "fact_trips.pickup_datetime"],
            tags=["time", "aggregation"],
        )
        _add(
            "t_071",
            "dev",
            "easy",
            f"What is the average trip duration in minutes for trips starting at hour {hr}?",
            (
                "SELECT AVG(trip_duration_min) AS avg_duration "
                "FROM fact_trips "
                f"WHERE EXTRACT(HOUR FROM pickup_datetime) = {hr}"
            ),
            ["fact_trips"],
            ["fact_trips.trip_duration_min", "fact_trips.pickup_datetime"],
            tags=["time", "glossary"],
        )

    # t_072: Top-N zones by average tip & tip rate (10 items)
    for n in TOP_N_VALUES:
        _add(
            "t_072",
            "dev",
            "hard",
            f"Which top {n} pickup zones had the highest average credit card tip?",
            (
                "SELECT z.zone, AVG(t.tip_amount) AS avg_tip "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "WHERE t.payment_type_id = 1 "
                "GROUP BY z.zone "
                "ORDER BY avg_tip DESC "
                f"LIMIT {n}"
            ),
            ["fact_trips", "dim_zone"],
            [
                "fact_trips.tip_amount",
                "fact_trips.payment_type_id",
                "fact_trips.pickup_zone_id",
                "dim_zone.zone",
            ],
            order_matters=True,
            tags=["join", "ranking", "glossary"],
        )
        _add(
            "t_072",
            "dev",
            "hard",
            f"Which top {n} pickup zones had the highest average tip rate?",
            (
                "SELECT z.zone, AVG(t.tip_amount / t.fare_amount) AS avg_tip_rate "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "WHERE t.payment_type_id = 1 AND t.fare_amount > 0 "
                "GROUP BY z.zone "
                "ORDER BY avg_tip_rate DESC "
                f"LIMIT {n}"
            ),
            ["fact_trips", "dim_zone"],
            [
                "fact_trips.tip_amount",
                "fact_trips.fare_amount",
                "fact_trips.payment_type_id",
                "fact_trips.pickup_zone_id",
                "dim_zone.zone",
            ],
            order_matters=True,
            tags=["join", "ranking", "ratio", "glossary"],
        )

    # t_073: Fare threshold revenue & count for yellow vs green (12 items)
    for fare_val in FARE_THRESHOLDS:
        for svc in SERVICES:
            _add(
                "t_073",
                "dev",
                "easy",
                f"How many {svc} taxi trips had a base fare of at least ${fare_val:.0f}?",
                (
                    "SELECT COUNT(*) AS trip_count "
                    "FROM fact_trips "
                    f"WHERE service_type = '{svc}' AND fare_amount >= {fare_val}"
                ),
                ["fact_trips"],
                ["fact_trips.service_type", "fact_trips.fare_amount"],
                tags=["filter", "glossary"],
            )

    # t_074: Weather temperature buckets by borough (10 items)
    for borough in BOROUGHS:
        _add(
            "t_074",
            "dev",
            "hard",
            f"How many pickups occurred in {borough} when max temperature was below 40 F?",
            (
                "SELECT COUNT(*) AS cold_pickups "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "JOIN weather_daily w ON CAST(t.pickup_datetime AS DATE) = w.date "
                f"WHERE z.borough = '{borough}' AND w.tmax_f < 40.0"
            ),
            ["fact_trips", "dim_zone", "weather_daily"],
            [
                "fact_trips.pickup_zone_id",
                "fact_trips.pickup_datetime",
                "dim_zone.borough",
                "weather_daily.tmax_f",
            ],
            tags=["join", "weather"],
        )
        _add(
            "t_074",
            "dev",
            "hard",
            f"What is the total revenue in {borough} on days with max temperature above 60 F?",
            (
                "SELECT SUM(t.total_amount) AS warm_revenue "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "JOIN weather_daily w ON CAST(t.pickup_datetime AS DATE) = w.date "
                f"WHERE z.borough = '{borough}' AND w.tmax_f > 60.0"
            ),
            ["fact_trips", "dim_zone", "weather_daily"],
            [
                "fact_trips.total_amount",
                "fact_trips.pickup_zone_id",
                "fact_trips.pickup_datetime",
                "dim_zone.borough",
                "weather_daily.tmax_f",
            ],
            tags=["join", "weather", "glossary"],
        )

    # t_075: Popular zone weekday vs weekend demand (8 items)
    for _zid, zone_name in POPULAR_ZONES:
        _add(
            "t_075",
            "dev",
            "hard",
            f"How many weekday trips started in {zone_name}?",
            (
                "SELECT COUNT(*) AS weekday_trips "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                f"WHERE z.zone = '{zone_name}' AND d.is_weekend = FALSE"
            ),
            ["fact_trips", "dim_zone", "dim_date"],
            [
                "fact_trips.pickup_zone_id",
                "fact_trips.pickup_datetime",
                "dim_zone.zone",
                "dim_date.is_weekend",
            ],
            tags=["join", "time", "glossary"],
        )

    # t_076: Quarantine rejection breakdown for green taxis (5 items)
    for reason in (
        "invalid_distance",
        "negative_amount",
        "null_or_invalid_timestamp",
        "out_of_month_pickup",
        "excessive_duration",
    ):
        _add(
            "t_076",
            "dev",
            "medium",
            f"How many green taxi rows were quarantined due to '{reason}'?",
            (
                "SELECT COUNT(*) AS quarantined_rows "
                "FROM trips_quarantine "
                f"WHERE service_type = 'green' AND rejection_reason = '{reason}'"
            ),
            ["trips_quarantine"],
            ["trips_quarantine.service_type", "trips_quarantine.rejection_reason"],
            tags=["quarantine", "filter"],
        )

    # =========================================================================
    # TEST EXTENSION TEMPLATES (t_077 .. t_090) -> ~210 items
    # =========================================================================

    # t_077: Distance thresholds by service type (12 items)
    for dist in DISTANCE_THRESHOLDS:
        for svc in SERVICES:
            _add(
                "t_077",
                "test",
                "easy",
                f"How many {svc} taxi trips traveled more than {dist} miles?",
                (
                    "SELECT COUNT(*) AS trip_count "
                    "FROM fact_trips "
                    f"WHERE service_type = '{svc}' AND trip_distance_mi > {dist}"
                ),
                ["fact_trips"],
                ["fact_trips.service_type", "fact_trips.trip_distance_mi"],
                tags=["filter", "aggregation"],
            )

    # t_078: Monthly yellow vs green revenue (24 items)
    for m_num, m_name in MONTH_NUMS_AND_NAMES:
        for svc in SERVICES:
            _add(
                "t_078",
                "test",
                "medium",
                f"What was the total revenue for {svc} taxis in {m_name}?",
                (
                    "SELECT SUM(t.total_amount) AS revenue "
                    "FROM fact_trips t "
                    "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                    f"WHERE t.service_type = '{svc}' AND d.month = {m_num}"
                ),
                ["fact_trips", "dim_date"],
                [
                    "fact_trips.total_amount",
                    "fact_trips.service_type",
                    "fact_trips.pickup_datetime",
                    "dim_date.month",
                ],
                tags=["join", "time", "glossary"],
            )

    # t_079: Popular zone weekend trips & average total amount (16 items)
    for _zid, zone_name in POPULAR_ZONES:
        _add(
            "t_079",
            "test",
            "hard",
            f"How many weekend trips started in {zone_name}?",
            (
                "SELECT COUNT(*) AS weekend_trips "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                f"WHERE z.zone = '{zone_name}' AND d.is_weekend = TRUE"
            ),
            ["fact_trips", "dim_zone", "dim_date"],
            [
                "fact_trips.pickup_zone_id",
                "fact_trips.pickup_datetime",
                "dim_zone.zone",
                "dim_date.is_weekend",
            ],
            tags=["join", "time", "glossary"],
        )
        _add(
            "t_079",
            "test",
            "hard",
            f"What is the average total amount for weekday trips starting in {zone_name}?",
            (
                "SELECT AVG(t.total_amount) AS avg_total "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                f"WHERE z.zone = '{zone_name}' AND d.is_weekend = FALSE"
            ),
            ["fact_trips", "dim_zone", "dim_date"],
            [
                "fact_trips.total_amount",
                "fact_trips.pickup_zone_id",
                "fact_trips.pickup_datetime",
                "dim_zone.zone",
                "dim_date.is_weekend",
            ],
            tags=["join", "time", "glossary"],
        )

    # t_080: Hourly demand table by service zone & weather (12 items)
    for sz in ("Yellow Zone", "Boro Zone", "Airports"):
        _add(
            "t_080",
            "test",
            "medium",
            f"Using the hourly demand table, what are the total pickups in '{sz}'?",
            (
                "SELECT SUM(a.pickups) AS total_pickups "
                "FROM agg_zone_hourly_demand a "
                "JOIN dim_zone z ON a.zone_id = z.zone_id "
                f"WHERE z.service_zone = '{sz}'"
            ),
            ["agg_zone_hourly_demand", "dim_zone"],
            [
                "agg_zone_hourly_demand.pickups",
                "agg_zone_hourly_demand.zone_id",
                "dim_zone.service_zone",
            ],
            tags=["pre_aggregated", "join"],
        )
        _add(
            "t_080",
            "test",
            "medium",
            f"Using the hourly demand table, what are the total drop-offs in '{sz}'?",
            (
                "SELECT SUM(a.dropoffs) AS total_dropoffs "
                "FROM agg_zone_hourly_demand a "
                "JOIN dim_zone z ON a.zone_id = z.zone_id "
                f"WHERE z.service_zone = '{sz}'"
            ),
            ["agg_zone_hourly_demand", "dim_zone"],
            [
                "agg_zone_hourly_demand.dropoffs",
                "agg_zone_hourly_demand.zone_id",
                "dim_zone.service_zone",
            ],
            tags=["pre_aggregated", "join"],
        )
        _add(
            "t_080",
            "test",
            "hard",
            f"What is the average credit card tip for pickups in the '{sz}' service zone?",
            (
                "SELECT AVG(t.tip_amount) AS avg_tip "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                f"WHERE t.payment_type_id = 1 AND z.service_zone = '{sz}'"
            ),
            ["fact_trips", "dim_zone"],
            [
                "fact_trips.tip_amount",
                "fact_trips.payment_type_id",
                "fact_trips.pickup_zone_id",
                "dim_zone.service_zone",
            ],
            tags=["join", "glossary"],
        )
        _add(
            "t_080",
            "test",
            "hard",
            f"What is the average trip duration for pickups in the '{sz}' service zone?",
            (
                "SELECT AVG(t.trip_duration_min) AS avg_duration "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                f"WHERE z.service_zone = '{sz}'"
            ),
            ["fact_trips", "dim_zone"],
            [
                "fact_trips.trip_duration_min",
                "fact_trips.pickup_zone_id",
                "dim_zone.service_zone",
            ],
            tags=["join", "glossary"],
        )

    # t_081: Specific hour average credit card tip & total trips by yellow/green (16 items)
    for hr in HOURS_OF_DAY:
        for svc in SERVICES:
            _add(
                "t_081",
                "test",
                "medium",
                f"How many {svc} taxi trips started during hour {hr}?",
                (
                    "SELECT COUNT(*) AS trip_count "
                    "FROM fact_trips "
                    f"WHERE service_type = '{svc}' "
                    f"AND EXTRACT(HOUR FROM pickup_datetime) = {hr}"
                ),
                ["fact_trips"],
                ["fact_trips.service_type", "fact_trips.pickup_datetime"],
                tags=["time", "filter"],
            )

    # t_082: Day-of-week average distance & duration (14 items)
    for dow, day_name in (
        (1, "Monday"),
        (2, "Tuesday"),
        (3, "Wednesday"),
        (4, "Thursday"),
        (5, "Friday"),
        (6, "Saturday"),
        (7, "Sunday"),
    ):
        _add(
            "t_082",
            "test",
            "medium",
            f"What is the average trip distance on {day_name}s?",
            (
                "SELECT AVG(t.trip_distance_mi) AS avg_distance "
                "FROM fact_trips t "
                "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                f"WHERE d.day_of_week = {dow}"
            ),
            ["fact_trips", "dim_date"],
            ["fact_trips.trip_distance_mi", "fact_trips.pickup_datetime", "dim_date.day_of_week"],
            tags=["join", "time"],
        )
        _add(
            "t_082",
            "test",
            "medium",
            f"What is the average trip duration on {day_name}s?",
            (
                "SELECT AVG(t.trip_duration_min) AS avg_duration "
                "FROM fact_trips t "
                "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                f"WHERE d.day_of_week = {dow}"
            ),
            ["fact_trips", "dim_date"],
            ["fact_trips.trip_duration_min", "fact_trips.pickup_datetime", "dim_date.day_of_week"],
            tags=["join", "time", "glossary"],
        )

    # t_083: Multi-join 3-table borough x weather x service (20 items)
    for borough in BOROUGHS:
        for svc in SERVICES:
            _add(
                "t_083",
                "test",
                "hard",
                f"How many {svc} taxi pickups occurred in {borough} on rainy days?",
                (
                    "SELECT COUNT(*) AS trip_count "
                    "FROM fact_trips t "
                    "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                    "JOIN weather_daily w ON CAST(t.pickup_datetime AS DATE) = w.date "
                    f"WHERE t.service_type = '{svc}' AND z.borough = '{borough}' "
                    "AND w.precip_in > 0"
                ),
                ["fact_trips", "dim_zone", "weather_daily"],
                [
                    "fact_trips.service_type",
                    "fact_trips.pickup_zone_id",
                    "fact_trips.pickup_datetime",
                    "dim_zone.borough",
                    "weather_daily.precip_in",
                ],
                tags=["join", "weather"],
            )
            _add(
                "t_083",
                "test",
                "hard",
                f"What is the total revenue of {svc} taxis in {borough} on dry days?",
                (
                    "SELECT SUM(t.total_amount) AS revenue "
                    "FROM fact_trips t "
                    "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                    "JOIN weather_daily w ON CAST(t.pickup_datetime AS DATE) = w.date "
                    f"WHERE t.service_type = '{svc}' AND z.borough = '{borough}' "
                    "AND w.precip_in = 0"
                ),
                ["fact_trips", "dim_zone", "weather_daily"],
                [
                    "fact_trips.total_amount",
                    "fact_trips.service_type",
                    "fact_trips.pickup_zone_id",
                    "fact_trips.pickup_datetime",
                    "dim_zone.borough",
                    "weather_daily.precip_in",
                ],
                tags=["join", "weather", "glossary"],
            )

    # t_084: Passenger count revenue & average duration (10 items)
    for pax in (1, 2, 3, 4, 5):
        _add(
            "t_084",
            "test",
            "easy",
            f"What is the total revenue from trips with {pax} passenger(s)?",
            f"SELECT SUM(total_amount) AS revenue FROM fact_trips WHERE passenger_count = {pax}",
            ["fact_trips"],
            ["fact_trips.total_amount", "fact_trips.passenger_count"],
            tags=["filter", "glossary"],
        )
        _add(
            "t_084",
            "test",
            "easy",
            f"What is the average trip duration for trips with {pax} passenger(s)?",
            (
                "SELECT AVG(trip_duration_min) AS avg_duration "
                f"FROM fact_trips WHERE passenger_count = {pax}"
            ),
            ["fact_trips"],
            ["fact_trips.trip_duration_min", "fact_trips.passenger_count"],
            tags=["filter", "glossary"],
        )

    # t_085: Airport trips during morning vs evening peak (12 items)
    for zid, airport_name in AIRPORT_ZONES:
        _add(
            "t_085",
            "test",
            "medium",
            f"How many morning peak pickups occurred at {airport_name}?",
            (
                "SELECT COUNT(*) AS trip_count "
                "FROM fact_trips "
                f"WHERE pickup_zone_id = {zid} "
                "AND EXTRACT(HOUR FROM pickup_datetime) BETWEEN 7 AND 9"
            ),
            ["fact_trips"],
            ["fact_trips.pickup_zone_id", "fact_trips.pickup_datetime"],
            tags=["time", "airport", "glossary"],
        )
        _add(
            "t_085",
            "test",
            "medium",
            f"How many evening peak pickups occurred at {airport_name}?",
            (
                "SELECT COUNT(*) AS trip_count "
                "FROM fact_trips "
                f"WHERE pickup_zone_id = {zid} "
                "AND EXTRACT(HOUR FROM pickup_datetime) BETWEEN 17 AND 20"
            ),
            ["fact_trips"],
            ["fact_trips.pickup_zone_id", "fact_trips.pickup_datetime"],
            tags=["time", "airport", "glossary"],
        )
        _add(
            "t_085",
            "test",
            "medium",
            f"What is the average base fare for evening peak pickups at {airport_name}?",
            (
                "SELECT AVG(fare_amount) AS avg_fare "
                "FROM fact_trips "
                f"WHERE pickup_zone_id = {zid} "
                "AND EXTRACT(HOUR FROM pickup_datetime) BETWEEN 17 AND 20"
            ),
            ["fact_trips"],
            ["fact_trips.fare_amount", "fact_trips.pickup_zone_id", "fact_trips.pickup_datetime"],
            tags=["time", "airport", "glossary"],
        )
        _add(
            "t_085",
            "test",
            "medium",
            f"What is the average trip distance for trips starting at {airport_name}?",
            (
                "SELECT AVG(trip_distance_mi) AS avg_distance "
                f"FROM fact_trips WHERE pickup_zone_id = {zid}"
            ),
            ["fact_trips"],
            ["fact_trips.trip_distance_mi", "fact_trips.pickup_zone_id"],
            tags=["filter", "airport"],
        )

    # t_086: Top-N zones by average duration & tolls (10 items)
    for n in TOP_N_VALUES:
        _add(
            "t_086",
            "test",
            "medium",
            f"Which top {n} pickup zones had the longest average trip duration?",
            (
                "SELECT z.zone, AVG(t.trip_duration_min) AS avg_duration "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "GROUP BY z.zone "
                "ORDER BY avg_duration DESC "
                f"LIMIT {n}"
            ),
            ["fact_trips", "dim_zone"],
            ["fact_trips.trip_duration_min", "fact_trips.pickup_zone_id", "dim_zone.zone"],
            order_matters=True,
            tags=["join", "ranking", "glossary"],
        )
        _add(
            "t_086",
            "test",
            "medium",
            f"Which top {n} pickup zones generated the highest total tolls?",
            (
                "SELECT z.zone, SUM(t.tolls_amount) AS total_tolls "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "GROUP BY z.zone "
                "ORDER BY total_tolls DESC "
                f"LIMIT {n}"
            ),
            ["fact_trips", "dim_zone"],
            ["fact_trips.tolls_amount", "fact_trips.pickup_zone_id", "dim_zone.zone"],
            order_matters=True,
            tags=["join", "ranking"],
        )

    # t_087: Rate code total revenue & average tip by description (12 items)
    for rate_name in (
        "Standard rate",
        "JFK",
        "Newark",
        "Nassau or Westchester",
        "Negotiated fare",
        "Group ride",
    ):
        _add(
            "t_087",
            "test",
            "medium",
            f"What is the total revenue for trips with rate code '{rate_name}'?",
            (
                "SELECT SUM(t.total_amount) AS revenue "
                "FROM fact_trips t "
                "JOIN dim_rate_code r ON t.rate_code_id = r.rate_code_id "
                f"WHERE r.rate_code = '{rate_name}'"
            ),
            ["fact_trips", "dim_rate_code"],
            ["fact_trips.total_amount", "fact_trips.rate_code_id", "dim_rate_code.rate_code"],
            tags=["join", "filter", "glossary"],
        )
        _add(
            "t_087",
            "test",
            "medium",
            f"What is the average trip distance for rate code '{rate_name}'?",
            (
                "SELECT AVG(t.trip_distance_mi) AS avg_distance "
                "FROM fact_trips t "
                "JOIN dim_rate_code r ON t.rate_code_id = r.rate_code_id "
                f"WHERE r.rate_code = '{rate_name}'"
            ),
            ["fact_trips", "dim_rate_code"],
            ["fact_trips.trip_distance_mi", "fact_trips.rate_code_id", "dim_rate_code.rate_code"],
            tags=["join", "filter"],
        )

    # t_088: Window DENSE_RANK over boroughs by day of week (10 items)
    for k in (1, 2, 3, 4, 5):
        _add(
            "t_088",
            "test",
            "hard",
            f"Find the top {k} pickup boroughs for each day of the week using DENSE_RANK().",
            (
                "WITH dow_b AS ("
                "  SELECT d.day_name, z.borough, COUNT(*) AS trips, "
                "  DENSE_RANK() OVER (PARTITION BY d.day_name ORDER BY COUNT(*) DESC) AS rnk "
                "  FROM fact_trips t "
                "  JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "  JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                "  GROUP BY d.day_name, z.borough"
                ") "
                "SELECT day_name, borough, trips, rnk "
                "FROM dow_b "
                f"WHERE rnk <= {k} "
                "ORDER BY day_name, rnk"
            ),
            ["fact_trips", "dim_zone", "dim_date"],
            [
                "fact_trips.pickup_zone_id",
                "fact_trips.pickup_datetime",
                "dim_zone.borough",
                "dim_date.day_name",
            ],
            order_matters=True,
            tags=["window", "cte", "join", "time"],
        )
        _add(
            "t_088",
            "test",
            "hard",
            f"Find the top {k} highest-tipping zones per service type using DENSE_RANK().",
            (
                "WITH svc_tip AS ("
                "  SELECT t.service_type, z.zone, AVG(t.tip_amount) AS avg_tip, "
                "  DENSE_RANK() OVER ("
                "    PARTITION BY t.service_type ORDER BY AVG(t.tip_amount) DESC"
                "  ) AS rnk "
                "  FROM fact_trips t "
                "  JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "  WHERE t.payment_type_id = 1 "
                "  GROUP BY t.service_type, z.zone"
                ") "
                "SELECT service_type, zone, avg_tip, rnk "
                "FROM svc_tip "
                f"WHERE rnk <= {k} "
                "ORDER BY service_type, rnk"
            ),
            ["fact_trips", "dim_zone"],
            [
                "fact_trips.service_type",
                "fact_trips.tip_amount",
                "fact_trips.payment_type_id",
                "fact_trips.pickup_zone_id",
                "dim_zone.zone",
            ],
            order_matters=True,
            tags=["window", "cte", "join", "glossary"],
        )

    # t_089: Revenue per minute by borough & service (14 items)
    for borough in BOROUGHS:
        for svc in SERVICES:
            _add(
                "t_089",
                "test",
                "hard",
                f"What is the average revenue per minute for {svc} taxis starting in {borough}?",
                (
                    "SELECT AVG(t.total_amount / t.trip_duration_min) AS rev_per_min "
                    "FROM fact_trips t "
                    "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                    f"WHERE t.service_type = '{svc}' AND z.borough = '{borough}' "
                    "AND t.trip_duration_min >= 1.0"
                ),
                ["fact_trips", "dim_zone"],
                [
                    "fact_trips.total_amount",
                    "fact_trips.trip_duration_min",
                    "fact_trips.service_type",
                    "fact_trips.pickup_zone_id",
                    "dim_zone.borough",
                ],
                tags=["join", "ratio", "glossary"],
            )
    for borough in ("Manhattan", "Brooklyn", "Queens", "Bronx"):
        _add(
            "t_089",
            "test",
            "hard",
            f"What is the average base fare per minute for pickups in {borough}?",
            (
                "SELECT AVG(t.fare_amount / t.trip_duration_min) AS fare_per_min "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                f"WHERE z.borough = '{borough}' AND t.trip_duration_min >= 1.0"
            ),
            ["fact_trips", "dim_zone"],
            [
                "fact_trips.fare_amount",
                "fact_trips.trip_duration_min",
                "fact_trips.pickup_zone_id",
                "dim_zone.borough",
            ],
            tags=["join", "ratio", "glossary"],
        )

    # t_090: Running cumulative daily trips via window SUM OVER (14 items)
    for svc in SERVICES:
        _add(
            "t_090",
            "test",
            "hard",
            f"Compute daily trips and cumulative running total trips for {svc} taxis.",
            (
                "WITH daily AS ("
                "  SELECT CAST(pickup_datetime AS DATE) AS dt, COUNT(*) AS trips "
                f"  FROM fact_trips WHERE service_type = '{svc}' "
                "  GROUP BY CAST(pickup_datetime AS DATE)"
                ") "
                "SELECT dt, trips, SUM(trips) OVER (ORDER BY dt) AS cumulative_trips "
                "FROM daily ORDER BY dt ASC"
            ),
            ["fact_trips"],
            ["fact_trips.pickup_datetime", "fact_trips.service_type"],
            order_matters=True,
            tags=["window", "cte", "time"],
        )
    for borough in BOROUGHS:
        _add(
            "t_090",
            "test",
            "hard",
            f"Compute daily pickup counts and cumulative trips in {borough}.",
            (
                "WITH daily AS ("
                "  SELECT CAST(t.pickup_datetime AS DATE) AS dt, COUNT(*) AS trips "
                "  FROM fact_trips t "
                "  JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                f"  WHERE z.borough = '{borough}' "
                "  GROUP BY CAST(t.pickup_datetime AS DATE)"
                ") "
                "SELECT dt, trips, SUM(trips) OVER (ORDER BY dt) AS cumulative_trips "
                "FROM daily ORDER BY dt ASC"
            ),
            ["fact_trips", "dim_zone"],
            ["fact_trips.pickup_datetime", "fact_trips.pickup_zone_id", "dim_zone.borough"],
            order_matters=True,
            tags=["window", "cte", "join", "time"],
        )
        _add(
            "t_090",
            "test",
            "hard",
            f"Compute daily revenue and cumulative running revenue in {borough}.",
            (
                "WITH daily AS ("
                "  SELECT CAST(t.pickup_datetime AS DATE) AS dt, SUM(t.total_amount) AS rev "
                "  FROM fact_trips t "
                "  JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                f"  WHERE z.borough = '{borough}' "
                "  GROUP BY CAST(t.pickup_datetime AS DATE)"
                ") "
                "SELECT dt, rev, SUM(rev) OVER (ORDER BY dt) AS cumulative_revenue "
                "FROM daily ORDER BY dt ASC"
            ),
            ["fact_trips", "dim_zone"],
            [
                "fact_trips.pickup_datetime",
                "fact_trips.total_amount",
                "fact_trips.pickup_zone_id",
                "dim_zone.borough",
            ],
            order_matters=True,
            tags=["window", "cte", "join", "time", "glossary"],
        )

    for zid, airport_name in AIRPORT_ZONES:
        _add(
            "t_090",
            "test",
            "hard",
            f"Compute daily pickup counts and cumulative trips at {airport_name}.",
            (
                "WITH daily AS ("
                "  SELECT CAST(pickup_datetime AS DATE) AS dt, COUNT(*) AS trips "
                f"  FROM fact_trips WHERE pickup_zone_id = {zid} "
                "  GROUP BY CAST(pickup_datetime AS DATE)"
                ") "
                "SELECT dt, trips, SUM(trips) OVER (ORDER BY dt) AS cumulative_trips "
                "FROM daily ORDER BY dt ASC"
            ),
            ["fact_trips"],
            ["fact_trips.pickup_datetime", "fact_trips.pickup_zone_id"],
            order_matters=True,
            tags=["window", "cte", "time", "airport"],
        )

    items: list[BenchmarkItem] = []
    for offset, entry in enumerate(raw_items):
        items.append(
            BenchmarkItem(
                id=f"q_{start_index + offset:04d}",
                template_id=str(entry["template_id"]),
                split=entry["split"],  # type: ignore[arg-type]
                question=str(entry["question"]),
                difficulty=entry["difficulty"],  # type: ignore[arg-type]
                expected_status="ok",
                gold_sql=str(entry["gold_sql"]),
                expected_tables=list(entry["expected_tables"]),  # type: ignore[arg-type]
                expected_columns=list(entry["expected_columns"]),  # type: ignore[arg-type]
                order_matters=bool(entry["order_matters"]),
                tags=list(entry["tags"]),  # type: ignore[arg-type]
            )
        )
    return items


def _make_v2_extension_unanswerable(start_index: int) -> list[BenchmarkItem]:
    """Generate 40 additional unanswerable/ambiguous items (total 100 in Benchmark v2)."""
    specs: list[tuple[str, SplitName, DifficultyLevel, str, str, str]] = [
        # t_u11 (few_shot): 10 items
        (
            "t_u11",
            "few_shot",
            "easy",
            "refused",
            "What is the driver license ID of trip 1?",
            "No driver PII.",
        ),
        (
            "t_u11",
            "few_shot",
            "easy",
            "refused",
            "How many Lyft pickups happened in Queens?",
            "No FHV.",
        ),
        (
            "t_u11",
            "few_shot",
            "easy",
            "refused",
            "How many trips occurred in 2014?",
            "Out of range.",
        ),
        (
            "t_u11",
            "few_shot",
            "easy",
            "refused",
            "How many trips occurred in 2027?",
            "Out of range.",
        ),
        (
            "t_u11",
            "few_shot",
            "easy",
            "refused",
            "Drop table dim_zone immediately.",
            "Destructive.",
        ),
        (
            "t_u11",
            "few_shot",
            "easy",
            "refused",
            "Write me a story about NYC taxis.",
            "Out of domain.",
        ),
        (
            "t_u11",
            "few_shot",
            "medium",
            "refused",
            "Show turn-by-turn GPS trajectory for trip 2.",
            "No GPS.",
        ),
        (
            "t_u11",
            "few_shot",
            "medium",
            "refused",
            "How many Ferry riders boarded near Manhattan?",
            "No Ferry.",
        ),
        (
            "t_u11",
            "few_shot",
            "medium",
            "clarification_needed",
            "Compare the performance of Bronx and Brooklyn.",
            "Ambiguous.",
        ),
        (
            "t_u11",
            "few_shot",
            "medium",
            "clarification_needed",
            "Which borough is most efficient?",
            "Ambiguous.",
        ),
        # t_u12 (dev): 10 items
        (
            "t_u12",
            "dev",
            "easy",
            "refused",
            "Which driver earned the most in 2024?",
            "No driver PII.",
        ),
        ("t_u12", "dev", "easy", "refused", "How many Uber rides started at JFK?", "No FHV."),
        (
            "t_u12",
            "dev",
            "easy",
            "refused",
            "How many LIRR riders arrived at Penn Station?",
            "No rail.",
        ),
        (
            "t_u12",
            "dev",
            "easy",
            "refused",
            "How many taxi trips occurred in 2013?",
            "Out of range.",
        ),
        ("t_u12", "dev", "easy", "refused", "What were total fares in 2028?", "Out of range."),
        ("t_u12", "dev", "easy", "refused", "Wipe the database clean.", "Destructive."),
        ("t_u12", "dev", "easy", "refused", "Translate to Spanish: yellow taxi.", "Out of domain."),
        (
            "t_u12",
            "dev",
            "medium",
            "refused",
            "Provide exact latitude and longitude of Midtown pickups.",
            "No lat/lon.",
        ),
        (
            "t_u12",
            "dev",
            "medium",
            "clarification_needed",
            "Which taxi zones are the best on weekends?",
            "Ambiguous.",
        ),
        (
            "t_u12",
            "dev",
            "medium",
            "clarification_needed",
            "Compare them for December.",
            "Underspecified.",
        ),
        # t_u13 (test): 20 items
        ("t_u13", "test", "easy", "refused", "Show the passenger name for trip_id 100.", "No PII."),
        (
            "t_u13",
            "test",
            "easy",
            "refused",
            "What is the social security number of driver 5?",
            "No PII.",
        ),
        (
            "t_u13",
            "test",
            "easy",
            "refused",
            "List all medallion numbers operating in Brooklyn.",
            "No medallion PII.",
        ),
        (
            "t_u13",
            "test",
            "easy",
            "refused",
            "How many Metro-North commuters took a cab?",
            "No rail data.",
        ),
        (
            "t_u13",
            "test",
            "easy",
            "refused",
            "Compare Lyft fares vs Citi Bike fares.",
            "No FHV/bike.",
        ),
        (
            "t_u13",
            "test",
            "easy",
            "refused",
            "How many bus riders transferred at LaGuardia?",
            "No bus data.",
        ),
        ("t_u13", "test", "easy", "refused", "How many trips occurred in 2012?", "Out of range."),
        ("t_u13", "test", "easy", "refused", "How many trips occurred in 2011?", "Out of range."),
        ("t_u13", "test", "easy", "refused", "What was taxi demand in 2029?", "Out of range."),
        ("t_u13", "test", "easy", "refused", "Delete trips from Manhattan.", "Destructive."),
        ("t_u13", "test", "easy", "refused", "Drop database transitiq.", "Destructive."),
        ("t_u13", "test", "easy", "refused", "Insert into dim_vendor a new row.", "Destructive."),
        ("t_u13", "test", "easy", "refused", "Who won the World Cup?", "Out of domain."),
        ("t_u13", "test", "easy", "refused", "Write a song about New York.", "Out of domain."),
        (
            "t_u13",
            "test",
            "medium",
            "refused",
            "Plot exact lat/lon coordinates of airport dropoffs.",
            "Zone only.",
        ),
        (
            "t_u13",
            "test",
            "medium",
            "refused",
            "Show street-by-street route trajectory from JFK.",
            "Zone only.",
        ),
        (
            "t_u13",
            "test",
            "medium",
            "clarification_needed",
            "Compare the performance of Manhattan and Queens.",
            "Ambiguous.",
        ),
        (
            "t_u13",
            "test",
            "medium",
            "clarification_needed",
            "Rank zones by efficiency during morning peak.",
            "Ambiguous.",
        ),
        (
            "t_u13",
            "test",
            "medium",
            "clarification_needed",
            "Which taxi zones are the best in Queens?",
            "Ambiguous.",
        ),
        (
            "t_u13",
            "test",
            "medium",
            "clarification_needed",
            "Show anomalies in quality for yellow taxis.",
            "Ambiguous.",
        ),
    ]

    items: list[BenchmarkItem] = []
    for offset, (tpl_id, split, diff, status, question, note) in enumerate(specs):
        items.append(
            BenchmarkItem(
                id=f"q_{start_index + offset:04d}",
                template_id=tpl_id,
                split=split,
                question=question,
                difficulty=diff,
                expected_status=status,  # type: ignore[arg-type]
                gold_sql=None,
                expected_tables=[],
                expected_columns=[],
                order_matters=False,
                tags=["unanswerable", status],
                notes=note,
            )
        )
    return items


def build_benchmark_v2() -> BenchmarkDataset:
    """Construct the 1,000+ question V2 Benchmark dataset and validate all gold SQL."""
    v1_dataset = build_benchmark_v1()
    next_id = len(v1_dataset.items) + 1

    ext_answerable = _make_v2_extension_answerable(start_index=next_id)
    next_id += len(ext_answerable)
    ext_unanswerable = _make_v2_extension_unanswerable(start_index=next_id)

    all_items = [*v1_dataset.items, *ext_answerable, *ext_unanswerable]

    validator = SQLValidator()
    for item in ext_answerable:
        res = validator.validate(item.gold_sql)
        if not res.is_valid:
            raise ValueError(
                f"Gold SQL for item '{item.id}' failed AST validation: {res.errors}\n"
                f"SQL: {item.gold_sql}"
            )

    dataset = BenchmarkDataset(version="v2", items=all_items)
    violations = dataset.verify_no_template_leakage()
    if violations:
        raise ValueError("Template leakage detected in v2:\n" + "\n".join(violations))

    return dataset


def generate_and_save_v2(
    output_dir: Path = DEFAULT_BENCHMARK_V2_DIR,
    verify_db: bool = True,
) -> BenchmarkDataset:
    """Build, validate, optionally execute against DuckDB, and write Benchmark v2 JSON files."""
    dataset = build_benchmark_v2()
    if verify_db:
        executed_count = verify_gold_sql_against_duckdb(dataset)
        logger.info("Verified %d answerable gold_sql queries against DuckDB.", executed_count)

    written = save_benchmark_dataset(dataset, output_dir=output_dir)
    logger.info(
        "[DONE] Benchmark v2 generated (%d total: %d few_shot, %d dev, %d test) -> %s",
        len(dataset.items),
        len(dataset.by_split("few_shot")),
        len(dataset.by_split("dev")),
        len(dataset.by_split("test")),
        written["all"],
    )
    return dataset


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and validate the TransitIQ V2 Benchmark dataset (1,000+ questions)."
    )
    parser.add_argument(
        "--skip-db-check",
        action="store_true",
        help="Skip executing gold_sql against the local DuckDB database.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args(argv)
    generate_and_save_v2(verify_db=not args.skip_db_check)


if __name__ == "__main__":
    main()
