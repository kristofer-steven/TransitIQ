"""Unit tests for Week 8 Plotly chart renderer, Docker Compose, and GitHub Actions CI config."""

from __future__ import annotations

from pathlib import Path

import yaml

from frontend.charts import build_plotly_figure

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_plotly_chart_builder_line_bar_histogram() -> None:
    """Verify build_plotly_figure generates valid Plotly figures for line, bar, and histogram."""
    # Bar chart
    bar_fig = build_plotly_figure(
        visualization={"type": "bar", "x": "borough", "y": "trip_count", "title": "By Borough"},
        columns=["borough", "trip_count"],
        rows=[["Manhattan", 150000], ["Brooklyn", 90000]],
    )
    assert bar_fig is not None
    assert len(bar_fig.data) == 1
    assert bar_fig.data[0].type == "bar"

    # Line chart
    line_fig = build_plotly_figure(
        visualization={"type": "line", "x": "hour", "y": "trips", "title": "Hourly Profile"},
        columns=["hour", "trips"],
        rows=[[7, 1200], [8, 2500], [9, 2100]],
    )
    assert line_fig is not None
    assert line_fig.data[0].type == "scatter"

    # Histogram
    hist_fig = build_plotly_figure(
        visualization={"type": "histogram", "x": "trip_distance_mi", "title": "Distances"},
        columns=["trip_distance_mi"],
        rows=[[1.2], [2.5], [3.8], [4.1], [6.0]],
    )
    assert hist_fig is not None
    assert hist_fig.data[0].type == "histogram"

    # Metric & table return None (rendered natively by Streamlit)
    assert (
        build_plotly_figure(
            visualization={"type": "metric", "metric_label": "Trips", "metric_value": 42},
            columns=["trips"],
            rows=[[42]],
        )
        is None
    )


def test_docker_compose_and_ci_yaml_valid() -> None:
    """Ensure docker-compose.yml and .github/workflows/ci.yml parse cleanly as valid YAML."""
    compose_path = REPO_ROOT / "docker-compose.yml"
    assert compose_path.is_file()
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    assert "api" in compose["services"]
    assert "frontend" in compose["services"]

    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    ci = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert "jobs" in ci
    assert "lint-test-and-smoke" in ci["jobs"]
