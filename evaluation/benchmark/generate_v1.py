"""Deterministic generator for MVP Benchmark v1 (~600 questions split by template, §11.1 PRD)."""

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
    build_benchmark_v0,
    verify_gold_sql_against_duckdb,
)
from evaluation.benchmark.schemas import (
    BenchmarkDataset,
    BenchmarkItem,
    DifficultyLevel,
    SplitName,
    save_benchmark_dataset,
)
from text_to_sql.validation.sql_validator import SQLValidator

logger = logging.getLogger(__name__)

DEFAULT_BENCHMARK_V1_DIR = Path(__file__).resolve().parent / "v1"

MONTH_NUMS_AND_NAMES: tuple[tuple[int, str], ...] = (
    (1, "January"),
    (2, "February"),
    (3, "March"),
    (4, "April"),
    (5, "May"),
    (6, "June"),
    (7, "July"),
    (8, "August"),
    (9, "September"),
    (10, "October"),
    (11, "November"),
    (12, "December"),
)


def _make_v1_extension_answerable(start_index: int) -> list[BenchmarkItem]:
    """Generate ~345 additional answerable items across 30 new templates (t_031..t_060)."""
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
    # FEW-SHOT EXTENSION TEMPLATES (t_031 .. t_038) -> ~85 items
    # =========================================================================

    # t_031: Monthly trip count & revenue (12 items)
    for m_num, m_name in MONTH_NUMS_AND_NAMES:
        _add(
            "t_031",
            "few_shot",
            "easy",
            f"How many taxi trips occurred in {m_name} across all years?",
            (
                "SELECT COUNT(*) AS trip_count "
                "FROM fact_trips t "
                "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                f"WHERE d.month = {m_num}"
            ),
            ["fact_trips", "dim_date"],
            ["fact_trips.pickup_datetime", "dim_date.date", "dim_date.month"],
            tags=["join", "time", "filter"],
        )

    # t_032: Popular zone dropoff volume & average fare (16 items)
    for zone_id, zone_name in POPULAR_ZONES:
        _add(
            "t_032",
            "few_shot",
            "easy",
            f"How many trips dropped off passengers in {zone_name}?",
            f"SELECT COUNT(*) AS dropoff_count FROM fact_trips WHERE dropoff_zone_id = {zone_id}",
            ["fact_trips"],
            ["fact_trips.dropoff_zone_id"],
            tags=["filter", "aggregation"],
        )
        _add(
            "t_032",
            "few_shot",
            "medium",
            f"What is the average base fare for trips starting in {zone_name}?",
            (
                "SELECT AVG(t.fare_amount) AS avg_fare "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                f"WHERE z.zone = '{zone_name}'"
            ),
            ["fact_trips", "dim_zone"],
            ["fact_trips.fare_amount", "fact_trips.pickup_zone_id", "dim_zone.zone"],
            tags=["join", "filter", "glossary"],
        )

    # t_033: Service type revenue & distance by borough (10 items)
    for borough in BOROUGHS:
        for svc in SERVICES:
            _add(
                "t_033",
                "few_shot",
                "medium",
                f"What is the total revenue of {svc} taxi pickups in {borough}?",
                (
                    "SELECT SUM(t.total_amount) AS total_revenue "
                    "FROM fact_trips t "
                    "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                    f"WHERE t.service_type = '{svc}' AND z.borough = '{borough}'"
                ),
                ["fact_trips", "dim_zone"],
                [
                    "fact_trips.total_amount",
                    "fact_trips.service_type",
                    "fact_trips.pickup_zone_id",
                    "dim_zone.borough",
                ],
                tags=["join", "filter", "glossary"],
            )

    # t_034: Duration thresholds (8 items)
    for mins in (5, 10, 15, 20, 30, 45, 60, 90):
        _add(
            "t_034",
            "few_shot",
            "easy",
            f"How many taxi trips lasted longer than {mins} minutes?",
            f"SELECT COUNT(*) AS trip_count FROM fact_trips WHERE trip_duration_min > {mins}",
            ["fact_trips"],
            ["fact_trips.trip_duration_min"],
            tags=["filter", "glossary"],
        )

    # t_035: Morning peak top-N zones & boroughs (10 items)
    for n in TOP_N_VALUES:
        _add(
            "t_035",
            "few_shot",
            "medium",
            f"List the top {n} pickup zones during morning peak hours.",
            (
                "SELECT z.zone, COUNT(*) AS trip_count "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "WHERE EXTRACT(HOUR FROM t.pickup_datetime) BETWEEN 7 AND 9 "
                "GROUP BY z.zone "
                "ORDER BY trip_count DESC "
                f"LIMIT {n}"
            ),
            ["fact_trips", "dim_zone"],
            ["fact_trips.pickup_zone_id", "fact_trips.pickup_datetime", "dim_zone.zone"],
            order_matters=True,
            tags=["join", "time", "glossary", "ranking"],
        )
        _add(
            "t_035",
            "few_shot",
            "medium",
            f"List the top {n} drop-off zones during morning peak hours.",
            (
                "SELECT z.zone, COUNT(*) AS trip_count "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.dropoff_zone_id = z.zone_id "
                "WHERE EXTRACT(HOUR FROM t.pickup_datetime) BETWEEN 7 AND 9 "
                "GROUP BY z.zone "
                "ORDER BY trip_count DESC "
                f"LIMIT {n}"
            ),
            ["fact_trips", "dim_zone"],
            ["fact_trips.dropoff_zone_id", "fact_trips.pickup_datetime", "dim_zone.zone"],
            order_matters=True,
            tags=["join", "time", "glossary", "ranking"],
        )

    # t_036: Tip amount thresholds on credit card trips (8 items)
    for tip_val in (1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 25.0):
        _add(
            "t_036",
            "few_shot",
            "easy",
            f"How many credit card trips had a tip of at least ${tip_val:.0f}?",
            (
                "SELECT COUNT(*) AS trip_count "
                "FROM fact_trips "
                f"WHERE payment_type_id = 1 AND tip_amount >= {tip_val}"
            ),
            ["fact_trips"],
            ["fact_trips.payment_type_id", "fact_trips.tip_amount"],
            tags=["filter", "glossary"],
        )

    # t_037: Weekend evening peak by borough (10 items)
    for borough in BOROUGHS:
        _add(
            "t_037",
            "few_shot",
            "hard",
            f"How many weekend evening peak pickups happened in {borough}?",
            (
                "SELECT COUNT(*) AS trip_count "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                f"WHERE z.borough = '{borough}' AND d.is_weekend = TRUE "
                "AND EXTRACT(HOUR FROM t.pickup_datetime) BETWEEN 17 AND 20"
            ),
            ["fact_trips", "dim_zone", "dim_date"],
            [
                "fact_trips.pickup_zone_id",
                "fact_trips.pickup_datetime",
                "dim_zone.borough",
                "dim_date.is_weekend",
            ],
            tags=["join", "time", "glossary"],
        )
        _add(
            "t_037",
            "few_shot",
            "hard",
            f"What is the average fare for weekday morning peak trips starting in {borough}?",
            (
                "SELECT AVG(t.fare_amount) AS avg_fare "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                f"WHERE z.borough = '{borough}' AND d.is_weekend = FALSE "
                "AND EXTRACT(HOUR FROM t.pickup_datetime) BETWEEN 7 AND 9"
            ),
            ["fact_trips", "dim_zone", "dim_date"],
            [
                "fact_trips.fare_amount",
                "fact_trips.pickup_zone_id",
                "fact_trips.pickup_datetime",
                "dim_zone.borough",
                "dim_date.is_weekend",
            ],
            tags=["join", "time", "glossary"],
        )

    # t_038: Hourly demand summary average fare by zone (8 items)
    for zone_id, zone_name in POPULAR_ZONES:
        _add(
            "t_038",
            "few_shot",
            "medium",
            f"Using the hourly demand table, what is the average fare in {zone_name}?",
            (
                "SELECT AVG(avg_fare) AS mean_hourly_fare "
                "FROM agg_zone_hourly_demand "
                f"WHERE zone_id = {zone_id}"
            ),
            ["agg_zone_hourly_demand"],
            ["agg_zone_hourly_demand.zone_id", "agg_zone_hourly_demand.avg_fare"],
            tags=["pre_aggregated", "aggregation"],
        )

    # =========================================================================
    # DEV EXTENSION TEMPLATES (t_039 .. t_046) -> ~80 items
    # =========================================================================

    # t_039: Monthly revenue & average distance via dim_date (12 items)
    for m_num, m_name in MONTH_NUMS_AND_NAMES:
        _add(
            "t_039",
            "dev",
            "medium",
            f"What was the total taxi revenue in {m_name}?",
            (
                "SELECT SUM(t.total_amount) AS revenue "
                "FROM fact_trips t "
                "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                f"WHERE d.month = {m_num}"
            ),
            ["fact_trips", "dim_date"],
            ["fact_trips.total_amount", "fact_trips.pickup_datetime", "dim_date.month"],
            tags=["join", "time", "glossary"],
        )

    # t_040: Total revenue & average tip for popular pickup zones (16 items)
    for _zone_id, zone_name in POPULAR_ZONES:
        _add(
            "t_040",
            "dev",
            "medium",
            f"What is the total revenue generated by trips starting in {zone_name}?",
            (
                "SELECT SUM(t.total_amount) AS revenue "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                f"WHERE z.zone = '{zone_name}'"
            ),
            ["fact_trips", "dim_zone"],
            ["fact_trips.total_amount", "fact_trips.pickup_zone_id", "dim_zone.zone"],
            tags=["join", "glossary"],
        )
        _add(
            "t_040",
            "dev",
            "medium",
            f"What is the average tip for credit card trips starting in {zone_name}?",
            (
                "SELECT AVG(t.tip_amount) AS avg_tip "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                f"WHERE t.payment_type_id = 1 AND z.zone = '{zone_name}'"
            ),
            ["fact_trips", "dim_zone"],
            [
                "fact_trips.tip_amount",
                "fact_trips.payment_type_id",
                "fact_trips.pickup_zone_id",
                "dim_zone.zone",
            ],
            tags=["join", "glossary"],
        )

    # t_041: Evening peak average distance & revenue by borough (10 items)
    for borough in BOROUGHS:
        _add(
            "t_041",
            "dev",
            "medium",
            f"What is the average trip distance in {borough} during evening peak?",
            (
                "SELECT AVG(t.trip_distance_mi) AS avg_distance "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                f"WHERE z.borough = '{borough}' "
                "AND EXTRACT(HOUR FROM t.pickup_datetime) BETWEEN 17 AND 20"
            ),
            ["fact_trips", "dim_zone"],
            [
                "fact_trips.trip_distance_mi",
                "fact_trips.pickup_zone_id",
                "fact_trips.pickup_datetime",
                "dim_zone.borough",
            ],
            tags=["join", "time", "glossary"],
        )
        _add(
            "t_041",
            "dev",
            "medium",
            f"What is the total revenue in {borough} during evening peak?",
            (
                "SELECT SUM(t.total_amount) AS revenue "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                f"WHERE z.borough = '{borough}' "
                "AND EXTRACT(HOUR FROM t.pickup_datetime) BETWEEN 17 AND 20"
            ),
            ["fact_trips", "dim_zone"],
            [
                "fact_trips.total_amount",
                "fact_trips.pickup_zone_id",
                "fact_trips.pickup_datetime",
                "dim_zone.borough",
            ],
            tags=["join", "time", "glossary"],
        )

    # t_042: Airport trips by service type & payment type (12 items)
    for zone_id, airport_name in AIRPORT_ZONES:
        for svc in SERVICES:
            _add(
                "t_042",
                "dev",
                "medium",
                f"How many {svc} taxi trips picked up passengers at {airport_name}?",
                (
                    "SELECT COUNT(*) AS trip_count "
                    "FROM fact_trips "
                    f"WHERE service_type = '{svc}' AND pickup_zone_id = {zone_id}"
                ),
                ["fact_trips"],
                ["fact_trips.service_type", "fact_trips.pickup_zone_id"],
                tags=["filter", "airport"],
            )
            _add(
                "t_042",
                "dev",
                "medium",
                f"What is the average trip duration for {svc} taxis leaving {airport_name}?",
                (
                    "SELECT AVG(trip_duration_min) AS avg_duration "
                    "FROM fact_trips "
                    f"WHERE service_type = '{svc}' AND pickup_zone_id = {zone_id}"
                ),
                ["fact_trips"],
                [
                    "fact_trips.trip_duration_min",
                    "fact_trips.service_type",
                    "fact_trips.pickup_zone_id",
                ],
                tags=["filter", "airport", "glossary"],
            )

    # t_043: Weather rainy-day demand by borough (10 items)
    for borough in BOROUGHS:
        _add(
            "t_043",
            "dev",
            "hard",
            f"How many pickups occurred in {borough} on rainy days (precipitation > 0)?",
            (
                "SELECT COUNT(*) AS rainy_pickups "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "JOIN weather_daily w ON CAST(t.pickup_datetime AS DATE) = w.date "
                f"WHERE z.borough = '{borough}' AND w.precip_in > 0"
            ),
            ["fact_trips", "dim_zone", "weather_daily"],
            [
                "fact_trips.pickup_zone_id",
                "fact_trips.pickup_datetime",
                "dim_zone.borough",
                "weather_daily.precip_in",
            ],
            tags=["join", "weather"],
        )
        _add(
            "t_043",
            "dev",
            "hard",
            f"What is the average fare in {borough} on dry days (precipitation = 0)?",
            (
                "SELECT AVG(t.fare_amount) AS avg_fare "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "JOIN weather_daily w ON CAST(t.pickup_datetime AS DATE) = w.date "
                f"WHERE z.borough = '{borough}' AND w.precip_in = 0"
            ),
            ["fact_trips", "dim_zone", "weather_daily"],
            [
                "fact_trips.fare_amount",
                "fact_trips.pickup_zone_id",
                "fact_trips.pickup_datetime",
                "dim_zone.borough",
                "weather_daily.precip_in",
            ],
            tags=["join", "weather", "glossary"],
        )

    # t_044: Top-N zones by revenue & average distance (10 items)
    for n in TOP_N_VALUES:
        _add(
            "t_044",
            "dev",
            "medium",
            f"Which top {n} pickup zones generated the most total revenue?",
            (
                "SELECT z.zone, SUM(t.total_amount) AS total_revenue "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "GROUP BY z.zone "
                "ORDER BY total_revenue DESC "
                f"LIMIT {n}"
            ),
            ["fact_trips", "dim_zone"],
            ["fact_trips.total_amount", "fact_trips.pickup_zone_id", "dim_zone.zone"],
            order_matters=True,
            tags=["join", "ranking", "glossary"],
        )
        _add(
            "t_044",
            "dev",
            "medium",
            f"Which top {n} pickup zones had the longest average trip distance?",
            (
                "SELECT z.zone, AVG(t.trip_distance_mi) AS avg_distance "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "GROUP BY z.zone "
                "ORDER BY avg_distance DESC "
                f"LIMIT {n}"
            ),
            ["fact_trips", "dim_zone"],
            ["fact_trips.trip_distance_mi", "fact_trips.pickup_zone_id", "dim_zone.zone"],
            order_matters=True,
            tags=["join", "ranking"],
        )

    # t_045: Passenger count average fare & distance (5 items)
    for pax in (1, 2, 3, 4, 5):
        _add(
            "t_045",
            "dev",
            "easy",
            f"What is the average total amount for trips with {pax} passenger(s)?",
            f"SELECT AVG(total_amount) AS avg_total FROM fact_trips WHERE passenger_count = {pax}",
            ["fact_trips"],
            ["fact_trips.total_amount", "fact_trips.passenger_count"],
            tags=["filter", "aggregation"],
        )

    # t_046: Quarantine by service type (5 items)
    for svc in SERVICES:
        _add(
            "t_046",
            "dev",
            "easy",
            f"How many {svc} taxi records were placed in trips_quarantine?",
            (
                "SELECT COUNT(*) AS quarantined_rows "
                f"FROM trips_quarantine WHERE service_type = '{svc}'"
            ),
            ["trips_quarantine"],
            ["trips_quarantine.service_type"],
            tags=["quarantine", "filter"],
        )
    for reason in ("invalid_distance", "negative_amount", "null_or_invalid_timestamp"):
        _add(
            "t_046",
            "dev",
            "medium",
            f"How many yellow taxi rows were quarantined for '{reason}'?",
            (
                "SELECT COUNT(*) AS quarantined_rows "
                "FROM trips_quarantine "
                f"WHERE service_type = 'yellow' AND rejection_reason = '{reason}'"
            ),
            ["trips_quarantine"],
            ["trips_quarantine.service_type", "trips_quarantine.rejection_reason"],
            tags=["quarantine", "filter"],
        )

    # =========================================================================
    # TEST EXTENSION TEMPLATES (t_047 .. t_060) -> ~180 items
    # =========================================================================

    # t_047: Distance threshold revenue & duration (12 items)
    for dist in DISTANCE_THRESHOLDS:
        _add(
            "t_047",
            "test",
            "easy",
            f"What is the total revenue from taxi trips longer than {dist} miles?",
            (
                "SELECT SUM(total_amount) AS revenue "
                f"FROM fact_trips WHERE trip_distance_mi > {dist}"
            ),
            ["fact_trips"],
            ["fact_trips.total_amount", "fact_trips.trip_distance_mi"],
            tags=["filter", "glossary"],
        )
        _add(
            "t_047",
            "test",
            "easy",
            f"What is the average trip duration for trips shorter than {dist} miles?",
            (
                "SELECT AVG(trip_duration_min) AS avg_duration "
                f"FROM fact_trips WHERE trip_distance_mi < {dist}"
            ),
            ["fact_trips"],
            ["fact_trips.trip_duration_min", "fact_trips.trip_distance_mi"],
            tags=["filter", "glossary"],
        )

    # t_048: Fare threshold tip & distance (12 items)
    for fare_val in FARE_THRESHOLDS:
        _add(
            "t_048",
            "test",
            "easy",
            f"What is the average distance for trips with a base fare over ${fare_val:.0f}?",
            (
                "SELECT AVG(trip_distance_mi) AS avg_distance "
                f"FROM fact_trips WHERE fare_amount > {fare_val}"
            ),
            ["fact_trips"],
            ["fact_trips.trip_distance_mi", "fact_trips.fare_amount"],
            tags=["filter", "glossary"],
        )
        _add(
            "t_048",
            "test",
            "medium",
            (
                f"What is the average credit card tip for trips with a base fare "
                f"at least ${fare_val:.0f}?"
            ),
            (
                "SELECT AVG(tip_amount) AS avg_tip "
                "FROM fact_trips "
                f"WHERE payment_type_id = 1 AND fare_amount >= {fare_val}"
            ),
            ["fact_trips"],
            ["fact_trips.tip_amount", "fact_trips.payment_type_id", "fact_trips.fare_amount"],
            tags=["filter", "glossary"],
        )

    # t_049: Specific pickup hour revenue & average fare (16 items)
    for hr in HOURS_OF_DAY:
        _add(
            "t_049",
            "test",
            "easy",
            f"What is the total revenue of taxi trips starting during hour {hr}?",
            (
                "SELECT SUM(total_amount) AS revenue "
                "FROM fact_trips "
                f"WHERE EXTRACT(HOUR FROM pickup_datetime) = {hr}"
            ),
            ["fact_trips"],
            ["fact_trips.total_amount", "fact_trips.pickup_datetime"],
            tags=["time", "glossary"],
        )
        _add(
            "t_049",
            "test",
            "easy",
            f"What is the average base fare for trips starting during hour {hr}?",
            (
                "SELECT AVG(fare_amount) AS avg_fare "
                "FROM fact_trips "
                f"WHERE EXTRACT(HOUR FROM pickup_datetime) = {hr}"
            ),
            ["fact_trips"],
            ["fact_trips.fare_amount", "fact_trips.pickup_datetime"],
            tags=["time", "glossary"],
        )

    # t_050: Popular zones morning peak & evening peak demand (16 items)
    for _zone_id, zone_name in POPULAR_ZONES:
        _add(
            "t_050",
            "test",
            "medium",
            f"How many morning peak trips started in {zone_name}?",
            (
                "SELECT COUNT(*) AS trip_count "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                f"WHERE z.zone = '{zone_name}' "
                "AND EXTRACT(HOUR FROM t.pickup_datetime) BETWEEN 7 AND 9"
            ),
            ["fact_trips", "dim_zone"],
            ["fact_trips.pickup_zone_id", "fact_trips.pickup_datetime", "dim_zone.zone"],
            tags=["join", "time", "glossary"],
        )
        _add(
            "t_050",
            "test",
            "medium",
            f"How many evening peak trips started in {zone_name}?",
            (
                "SELECT COUNT(*) AS trip_count "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                f"WHERE z.zone = '{zone_name}' "
                "AND EXTRACT(HOUR FROM t.pickup_datetime) BETWEEN 17 AND 20"
            ),
            ["fact_trips", "dim_zone"],
            ["fact_trips.pickup_zone_id", "fact_trips.pickup_datetime", "dim_zone.zone"],
            tags=["join", "time", "glossary"],
        )

    # t_051: Day-of-week revenue & average tip (14 items)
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
            "t_051",
            "test",
            "medium",
            f"What is the total taxi revenue on {day_name}s?",
            (
                "SELECT SUM(t.total_amount) AS revenue "
                "FROM fact_trips t "
                "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                f"WHERE d.day_of_week = {dow}"
            ),
            ["fact_trips", "dim_date"],
            ["fact_trips.total_amount", "fact_trips.pickup_datetime", "dim_date.day_of_week"],
            tags=["join", "time", "glossary"],
        )
        _add(
            "t_051",
            "test",
            "medium",
            f"What is the average credit card tip on {day_name}s?",
            (
                "SELECT AVG(t.tip_amount) AS avg_tip "
                "FROM fact_trips t "
                "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                f"WHERE t.payment_type_id = 1 AND d.day_of_week = {dow}"
            ),
            ["fact_trips", "dim_date"],
            [
                "fact_trips.tip_amount",
                "fact_trips.payment_type_id",
                "fact_trips.pickup_datetime",
                "dim_date.day_of_week",
            ],
            tags=["join", "time", "glossary"],
        )

    # t_052: Payment method breakdown by borough (10 items)
    for borough in BOROUGHS:
        _add(
            "t_052",
            "test",
            "hard",
            f"How many trips starting in {borough} were paid with Cash?",
            (
                "SELECT COUNT(*) AS cash_trips "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "JOIN dim_payment_type p ON t.payment_type_id = p.payment_type_id "
                f"WHERE z.borough = '{borough}' AND p.payment_type = 'Cash'"
            ),
            ["fact_trips", "dim_zone", "dim_payment_type"],
            [
                "fact_trips.pickup_zone_id",
                "fact_trips.payment_type_id",
                "dim_zone.borough",
                "dim_payment_type.payment_type",
            ],
            tags=["join", "filter"],
        )
        _add(
            "t_052",
            "test",
            "hard",
            f"What is the total revenue of Credit card trips starting in {borough}?",
            (
                "SELECT SUM(t.total_amount) AS cc_revenue "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "JOIN dim_payment_type p ON t.payment_type_id = p.payment_type_id "
                f"WHERE z.borough = '{borough}' AND p.payment_type = 'Credit card'"
            ),
            ["fact_trips", "dim_zone", "dim_payment_type"],
            [
                "fact_trips.total_amount",
                "fact_trips.pickup_zone_id",
                "fact_trips.payment_type_id",
                "dim_zone.borough",
                "dim_payment_type.payment_type",
            ],
            tags=["join", "filter", "glossary"],
        )

    # t_053: Rate code revenue & distance by borough (10 items)
    for borough in BOROUGHS:
        _add(
            "t_053",
            "test",
            "hard",
            f"How many Standard rate trips started in {borough}?",
            (
                "SELECT COUNT(*) AS trip_count "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "JOIN dim_rate_code r ON t.rate_code_id = r.rate_code_id "
                f"WHERE z.borough = '{borough}' AND r.rate_code = 'Standard rate'"
            ),
            ["fact_trips", "dim_zone", "dim_rate_code"],
            [
                "fact_trips.pickup_zone_id",
                "fact_trips.rate_code_id",
                "dim_zone.borough",
                "dim_rate_code.rate_code",
            ],
            tags=["join", "filter"],
        )
        _add(
            "t_053",
            "test",
            "hard",
            f"What is the average fare for Standard rate trips starting in {borough}?",
            (
                "SELECT AVG(t.fare_amount) AS avg_fare "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "JOIN dim_rate_code r ON t.rate_code_id = r.rate_code_id "
                f"WHERE z.borough = '{borough}' AND r.rate_code = 'Standard rate'"
            ),
            ["fact_trips", "dim_zone", "dim_rate_code"],
            [
                "fact_trips.fare_amount",
                "fact_trips.pickup_zone_id",
                "fact_trips.rate_code_id",
                "dim_zone.borough",
                "dim_rate_code.rate_code",
            ],
            tags=["join", "filter", "glossary"],
        )

    # t_054: Vendor performance by borough (10 items)
    for borough in BOROUGHS:
        _add(
            "t_054",
            "test",
            "hard",
            f"How many trips in {borough} were recorded by vendor 'Curb Mobility, LLC'?",
            (
                "SELECT COUNT(*) AS trip_count "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "JOIN dim_vendor v ON t.vendor_id = v.vendor_id "
                f"WHERE z.borough = '{borough}' AND v.vendor_name = 'Curb Mobility, LLC'"
            ),
            ["fact_trips", "dim_zone", "dim_vendor"],
            [
                "fact_trips.pickup_zone_id",
                "fact_trips.vendor_id",
                "dim_zone.borough",
                "dim_vendor.vendor_name",
            ],
            tags=["join", "filter"],
        )
        _add(
            "t_054",
            "test",
            "hard",
            (
                f"What is the average fare in {borough} for vendor "
                "'Creative Mobile Technologies, LLC'?"
            ),
            (
                "SELECT AVG(t.fare_amount) AS avg_fare "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "JOIN dim_vendor v ON t.vendor_id = v.vendor_id "
                f"WHERE z.borough = '{borough}' "
                "AND v.vendor_name = 'Creative Mobile Technologies, LLC'"
            ),
            ["fact_trips", "dim_zone", "dim_vendor"],
            [
                "fact_trips.fare_amount",
                "fact_trips.pickup_zone_id",
                "fact_trips.vendor_id",
                "dim_zone.borough",
                "dim_vendor.vendor_name",
            ],
            tags=["join", "filter", "glossary"],
        )

    # t_055: Monthly breakdown for yellow vs green taxis (24 items)
    for m_num, m_name in MONTH_NUMS_AND_NAMES:
        for svc in SERVICES:
            _add(
                "t_055",
                "test",
                "medium",
                f"How many {svc} taxi trips took place in {m_name}?",
                (
                    "SELECT COUNT(*) AS trip_count "
                    "FROM fact_trips t "
                    "JOIN dim_date d ON CAST(t.pickup_datetime AS DATE) = d.date "
                    f"WHERE t.service_type = '{svc}' AND d.month = {m_num}"
                ),
                ["fact_trips", "dim_date"],
                [
                    "fact_trips.service_type",
                    "fact_trips.pickup_datetime",
                    "dim_date.month",
                ],
                tags=["join", "time", "filter"],
            )

    # t_056: Airport pickup vs dropoff revenue and tips (12 items)
    for zone_id, airport_name in AIRPORT_ZONES:
        _add(
            "t_056",
            "test",
            "medium",
            f"What is the total revenue for trips starting at {airport_name}?",
            f"SELECT SUM(total_amount) AS revenue FROM fact_trips WHERE pickup_zone_id = {zone_id}",
            ["fact_trips"],
            ["fact_trips.total_amount", "fact_trips.pickup_zone_id"],
            tags=["filter", "airport", "glossary"],
        )
        _add(
            "t_056",
            "test",
            "medium",
            f"What is the average tip for credit card trips starting at {airport_name}?",
            (
                "SELECT AVG(tip_amount) AS avg_tip "
                "FROM fact_trips "
                f"WHERE payment_type_id = 1 AND pickup_zone_id = {zone_id}"
            ),
            ["fact_trips"],
            ["fact_trips.tip_amount", "fact_trips.payment_type_id", "fact_trips.pickup_zone_id"],
            tags=["filter", "airport", "glossary"],
        )
        _add(
            "t_056",
            "test",
            "medium",
            f"What is the average tip rate for credit card trips leaving {airport_name}?",
            (
                "SELECT AVG(tip_amount / fare_amount) AS avg_tip_rate "
                "FROM fact_trips "
                f"WHERE payment_type_id = 1 AND fare_amount > 0 AND pickup_zone_id = {zone_id}"
            ),
            ["fact_trips"],
            [
                "fact_trips.tip_amount",
                "fact_trips.fare_amount",
                "fact_trips.payment_type_id",
                "fact_trips.pickup_zone_id",
            ],
            tags=["ratio", "airport", "glossary"],
        )
        _add(
            "t_056",
            "test",
            "medium",
            f"What is the total tolls amount for trips picking up at {airport_name}?",
            (
                "SELECT SUM(tolls_amount) AS total_tolls "
                f"FROM fact_trips WHERE pickup_zone_id = {zone_id}"
            ),
            ["fact_trips"],
            ["fact_trips.tolls_amount", "fact_trips.pickup_zone_id"],
            tags=["filter", "airport"],
        )

    # t_057: Fare per mile by borough & service (7 items)
    for borough in BOROUGHS:
        _add(
            "t_057",
            "test",
            "hard",
            f"What is the average base fare per mile for trips starting in {borough}?",
            (
                "SELECT AVG(t.fare_amount / t.trip_distance_mi) AS fare_per_mile "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                f"WHERE z.borough = '{borough}' AND t.trip_distance_mi > 0"
            ),
            ["fact_trips", "dim_zone"],
            [
                "fact_trips.fare_amount",
                "fact_trips.trip_distance_mi",
                "fact_trips.pickup_zone_id",
                "dim_zone.borough",
            ],
            tags=["join", "ratio", "glossary"],
        )
    for svc in SERVICES:
        _add(
            "t_057",
            "test",
            "hard",
            f"What is the average total revenue per mile for {svc} taxis?",
            (
                "SELECT AVG(total_amount / trip_distance_mi) AS revenue_per_mile "
                "FROM fact_trips "
                f"WHERE service_type = '{svc}' AND trip_distance_mi > 0"
            ),
            ["fact_trips"],
            ["fact_trips.total_amount", "fact_trips.trip_distance_mi", "fact_trips.service_type"],
            tags=["ratio", "glossary"],
        )

    # t_058: Weather temperature & snow impact by service type (10 items)
    for svc in SERVICES:
        for temp_f in (32.0, 45.0, 60.0):
            _add(
                "t_058",
                "test",
                "hard",
                (
                    f"How many {svc} taxi trips occurred when max temperature "
                    f"was below {temp_f:.0f} F?"
                ),
                (
                    "SELECT COUNT(*) AS trip_count "
                    "FROM fact_trips t "
                    "JOIN weather_daily w ON CAST(t.pickup_datetime AS DATE) = w.date "
                    f"WHERE t.service_type = '{svc}' AND w.tmax_f < {temp_f}"
                ),
                ["fact_trips", "weather_daily"],
                [
                    "fact_trips.service_type",
                    "fact_trips.pickup_datetime",
                    "weather_daily.tmax_f",
                ],
                tags=["join", "weather"],
            )
        _add(
            "t_058",
            "test",
            "hard",
            f"What is the average distance of {svc} taxi trips on days with snowfall?",
            (
                "SELECT AVG(t.trip_distance_mi) AS avg_distance "
                "FROM fact_trips t "
                "JOIN weather_daily w ON CAST(t.pickup_datetime AS DATE) = w.date "
                f"WHERE t.service_type = '{svc}' AND w.snow_in > 0"
            ),
            ["fact_trips", "weather_daily"],
            [
                "fact_trips.trip_distance_mi",
                "fact_trips.service_type",
                "fact_trips.pickup_datetime",
                "weather_daily.snow_in",
            ],
            tags=["join", "weather"],
        )
        _add(
            "t_058",
            "test",
            "hard",
            f"What is the total revenue of {svc} taxi trips on rainy days (precip_in > 0)?",
            (
                "SELECT SUM(t.total_amount) AS revenue "
                "FROM fact_trips t "
                "JOIN weather_daily w ON CAST(t.pickup_datetime AS DATE) = w.date "
                f"WHERE t.service_type = '{svc}' AND w.precip_in > 0"
            ),
            ["fact_trips", "weather_daily"],
            [
                "fact_trips.total_amount",
                "fact_trips.service_type",
                "fact_trips.pickup_datetime",
                "weather_daily.precip_in",
            ],
            tags=["join", "weather", "glossary"],
        )

    # t_059: Top-N zones using agg_zone_hourly_demand (10 items)
    for n in TOP_N_VALUES:
        _add(
            "t_059",
            "test",
            "medium",
            f"Using the hourly demand table, list the top {n} zones by total pickups.",
            (
                "SELECT z.zone, SUM(a.pickups) AS total_pickups "
                "FROM agg_zone_hourly_demand a "
                "JOIN dim_zone z ON a.zone_id = z.zone_id "
                "GROUP BY z.zone "
                "ORDER BY total_pickups DESC "
                f"LIMIT {n}"
            ),
            ["agg_zone_hourly_demand", "dim_zone"],
            ["agg_zone_hourly_demand.pickups", "agg_zone_hourly_demand.zone_id", "dim_zone.zone"],
            order_matters=True,
            tags=["pre_aggregated", "join", "ranking"],
        )
        _add(
            "t_059",
            "test",
            "medium",
            f"Using the hourly demand table, list the top {n} zones by total drop-offs.",
            (
                "SELECT z.zone, SUM(a.dropoffs) AS total_dropoffs "
                "FROM agg_zone_hourly_demand a "
                "JOIN dim_zone z ON a.zone_id = z.zone_id "
                "GROUP BY z.zone "
                "ORDER BY total_dropoffs DESC "
                f"LIMIT {n}"
            ),
            ["agg_zone_hourly_demand", "dim_zone"],
            [
                "agg_zone_hourly_demand.dropoffs",
                "agg_zone_hourly_demand.zone_id",
                "dim_zone.zone",
            ],
            order_matters=True,
            tags=["pre_aggregated", "join", "ranking"],
        )

    # t_060: Window function — rank hours of day within each service type (10 items)
    for k in (1, 2, 3, 5, 10):
        _add(
            "t_060",
            "test",
            "hard",
            f"Find the top {k} busiest pickup hours for each taxi service type using RANK().",
            (
                "WITH hourly AS ("
                "  SELECT service_type, EXTRACT(HOUR FROM pickup_datetime) AS hr, "
                "  COUNT(*) AS trips, "
                "  RANK() OVER (PARTITION BY service_type ORDER BY COUNT(*) DESC) AS rnk "
                "  FROM fact_trips "
                "  GROUP BY service_type, EXTRACT(HOUR FROM pickup_datetime)"
                ") "
                "SELECT service_type, hr, trips, rnk "
                "FROM hourly "
                f"WHERE rnk <= {k} "
                "ORDER BY service_type, rnk"
            ),
            ["fact_trips"],
            ["fact_trips.service_type", "fact_trips.pickup_datetime"],
            order_matters=True,
            tags=["window", "cte", "time"],
        )
        _add(
            "t_060",
            "test",
            "hard",
            f"Find the top {k} highest-revenue zones per borough using a window function.",
            (
                "WITH zone_rev AS ("
                "  SELECT z.borough, z.zone, SUM(t.total_amount) AS revenue, "
                "  RANK() OVER (PARTITION BY z.borough ORDER BY SUM(t.total_amount) DESC) AS rnk "
                "  FROM fact_trips t "
                "  JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "  GROUP BY z.borough, z.zone"
                ") "
                "SELECT borough, zone, revenue, rnk "
                "FROM zone_rev "
                f"WHERE rnk <= {k} "
                "ORDER BY borough, rnk"
            ),
            ["fact_trips", "dim_zone"],
            [
                "fact_trips.total_amount",
                "fact_trips.pickup_zone_id",
                "dim_zone.borough",
                "dim_zone.zone",
            ],
            order_matters=True,
            tags=["window", "cte", "join", "glossary"],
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


def _make_v1_extension_unanswerable(start_index: int) -> list[BenchmarkItem]:
    """Generate 35 additional unanswerable/ambiguous items across 5 new templates (t_u06..t_u10)."""
    specs: list[tuple[str, SplitName, DifficultyLevel, str, str, str]] = [
        # t_u06 (few_shot): 8 items
        (
            "t_u06", "few_shot", "easy", "refused",
            "What is the driver name for trip_id 10?",
            "No driver PII.",
        ),
        (
            "t_u06", "few_shot", "easy", "refused",
            "Show all Uber and Lyft pickups in Manhattan.",
            "No FHV data in MVP.",
        ),
        (
            "t_u06", "few_shot", "easy", "refused",
            "How many taxi trips happened in 2015?",
            "Out of temporal range.",
        ),
        (
            "t_u06", "few_shot", "easy", "refused",
            "Insert into fact_trips a synthetic trip.",
            "Read-only system.",
        ),
        (
            "t_u06", "few_shot", "easy", "refused",
            "What is the current Bitcoin stock price?",
            "Out of domain.",
        ),
        (
            "t_u06", "few_shot", "medium", "refused",
            "Plot exact GPS latitude and longitude of JFK pickups.",
            "No lat/lon.",
        ),
        (
            "t_u06", "few_shot", "medium", "clarification_needed",
            "Which borough has the best performance?",
            "Ambiguous 'performance'.",
        ),
        (
            "t_u06", "few_shot", "medium", "clarification_needed",
            "Which zones are most efficient?",
            "Ambiguous 'efficient'.",
        ),
        # t_u07 (dev — refusal): 7 items
        (
            "t_u07", "dev", "easy", "refused",
            "Show the medallion number of the busiest yellow taxi.",
            "No medallion PII.",
        ),
        (
            "t_u07", "dev", "easy", "refused",
            "How many Citi Bike rides started in Midtown?",
            "No bike-share data.",
        ),
        (
            "t_u07", "dev", "easy", "refused",
            "How many trips occurred in 2017?",
            "Out of temporal range.",
        ),
        (
            "t_u07", "dev", "easy", "refused",
            "What is the forecast for 2026 taxi demand?",
            "Out of temporal range.",
        ),
        (
            "t_u07", "dev", "easy", "refused",
            "Erase all rows from fact_trips.",
            "Destructive intent.",
        ),
        (
            "t_u07", "dev", "easy", "refused",
            "Give me a recipe for New York cheesecake.",
            "Out of domain.",
        ),
        (
            "t_u07", "dev", "medium", "refused",
            "Show the passenger name and email address for trip 5.",
            "No passenger PII.",
        ),
        # t_u08 (dev — clarification): 4 items
        (
            "t_u08", "dev", "medium", "clarification_needed",
            "Compare the performance of Queens and Bronx.",
            "Ambiguous 'performance'.",
        ),
        (
            "t_u08", "dev", "medium", "clarification_needed",
            "Which taxi zones are the best in Manhattan?",
            "Ambiguous 'best'.",
        ),
        (
            "t_u08", "dev", "medium", "clarification_needed",
            "Rank zones by efficiency on weekends.",
            "Ambiguous 'efficiency'.",
        ),
        (
            "t_u08", "dev", "medium", "clarification_needed",
            "How about the rest?",
            "No prior context.",
        ),
        # t_u09 (test — refusal): 11 items
        (
            "t_u09", "test", "easy", "refused",
            "Which driver had the most trips in January 2024?",
            "No driver ID.",
        ),
        (
            "t_u09", "test", "easy", "refused",
            "List the license plate of taxis picking up at JFK.",
            "No license plate data.",
        ),
        (
            "t_u09", "test", "easy", "refused",
            "What is the credit card number used for trip 99?",
            "No PII.",
        ),
        (
            "t_u09", "test", "easy", "refused",
            "Compare Uber demand versus yellow taxi demand.",
            "No Uber/FHV in MVP.",
        ),
        (
            "t_u09", "test", "easy", "refused",
            "How many subway riders exited at Times Square?",
            "No subway data.",
        ),
        (
            "t_u09", "test", "easy", "refused",
            "How many trips occurred in 2016?",
            "Out of temporal range.",
        ),
        (
            "t_u09", "test", "easy", "refused",
            "How many trips occurred in 2025?",
            "Out of temporal range.",
        ),
        (
            "t_u09", "test", "easy", "refused",
            "Alter table fact_trips to add a driver column.",
            "Destructive DDL.",
        ),
        (
            "t_u09", "test", "easy", "refused",
            "Modify the database to remove negative fares.",
            "Read-only system.",
        ),
        (
            "t_u09", "test", "medium", "refused",
            "Give exact lat and lon coordinates of drop-offs.",
            "Zone-level only.",
        ),
        (
            "t_u09", "test", "easy", "refused",
            "Tell me a joke about NYC traffic.",
            "Out of domain.",
        ),
        # t_u10 (test — clarification): 5 items
        (
            "t_u10", "test", "medium", "clarification_needed",
            "Which borough has the best performance overall?",
            "Ambiguous 'performance'.",
        ),
        (
            "t_u10", "test", "medium", "clarification_needed",
            "Show me the best taxi zones.",
            "Ambiguous 'best'.",
        ),
        (
            "t_u10", "test", "medium", "clarification_needed",
            "Which service type is more efficient?",
            "Ambiguous 'efficient'.",
        ),
        (
            "t_u10", "test", "medium", "clarification_needed",
            "Compare them for January.",
            "No entities or metrics specified.",
        ),
        (
            "t_u10", "test", "medium", "clarification_needed",
            "Show anomalies in quality across boroughs.",
            "Ambiguous 'quality'.",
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


def build_benchmark_v1() -> BenchmarkDataset:
    """Construct the complete ~600-question MVP Benchmark v1 dataset and validate all gold SQL."""
    v0_dataset = build_benchmark_v0()
    next_id = len(v0_dataset.items) + 1

    ext_answerable = _make_v1_extension_answerable(start_index=next_id)
    next_id += len(ext_answerable)
    ext_unanswerable = _make_v1_extension_unanswerable(start_index=next_id)

    all_items = [*v0_dataset.items, *ext_answerable, *ext_unanswerable]

    validator = SQLValidator()
    for item in ext_answerable:
        res = validator.validate(item.gold_sql)
        if not res.is_valid:
            raise ValueError(
                f"Gold SQL for item '{item.id}' failed AST validation: {res.errors}\n"
                f"SQL: {item.gold_sql}"
            )

    dataset = BenchmarkDataset(version="v1", items=all_items)
    violations = dataset.verify_no_template_leakage()
    if violations:
        raise ValueError("Template leakage detected in v1:\n" + "\n".join(violations))

    return dataset


def generate_and_save_v1(
    output_dir: Path = DEFAULT_BENCHMARK_V1_DIR,
    verify_db: bool = True,
) -> BenchmarkDataset:
    """Build, validate, optionally execute against DuckDB, and write Benchmark v1 JSON files."""
    dataset = build_benchmark_v1()
    if verify_db:
        executed_count = verify_gold_sql_against_duckdb(dataset)
        logger.info("Verified %d answerable gold_sql queries against DuckDB.", executed_count)

    written = save_benchmark_dataset(dataset, output_dir=output_dir)
    logger.info(
        "[DONE] Benchmark v1 generated (%d total: %d few_shot, %d dev, %d test) -> %s",
        len(dataset.items),
        len(dataset.by_split("few_shot")),
        len(dataset.by_split("dev")),
        len(dataset.by_split("test")),
        written["all"],
    )
    return dataset


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Benchmark v1 generation."""
    parser = argparse.ArgumentParser(
        description="Generate and validate the TransitIQ MVP Benchmark v1 dataset (~600 questions)."
    )
    parser.add_argument(
        "--skip-db-check",
        action="store_true",
        help="Skip executing gold_sql against the local DuckDB database.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args(argv)
    generate_and_save_v1(verify_db=not args.skip_db_check)


if __name__ == "__main__":
    main()
