"""Unit tests for Ollama adapter, Experiment F multi-model runner, and PyTorch forecaster."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from data.preprocessing.build_duckdb import build_star_schema
from evaluation.multimodel import compute_pareto_frontier, run_multimodel_evaluation
from ml.forecasting.backtest import run_three_way_forecast_comparison
from ml.forecasting.features import FEATURE_COLUMNS, generate_synthetic_zone_hourly_panel
from tests.test_data_quality import _create_mini_raw_environment
from text_to_sql.config import TextToSQLSettings
from text_to_sql.generation.llm_adapter import OllamaLLMAdapter, create_llm_adapter

HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_create_llm_adapter_ollama() -> None:
    cfg = TextToSQLSettings(
        llm_provider="ollama",
        llm_model="qwen2.5-coder:7b",
        ollama_base_url="http://localhost:11434",
    )
    adapter = create_llm_adapter(cfg=cfg)
    assert isinstance(adapter, OllamaLLMAdapter)
    assert adapter.provider_name == "ollama"
    assert cfg.estimate_cost_usd(1000, 500) == 0.0


def test_ollama_adapter_mock_http_and_zero_cost(monkeypatch: Any) -> None:
    expected_payload = {
        "status": "ok",
        "sql": "SELECT COUNT(*) AS trip_count FROM fact_trips LIMIT 10",
        "referenced_tables": ["fact_trips"],
        "referenced_columns": ["fact_trips.trip_id"],
        "assumptions": ["local open-weights model test"],
    }

    class _FakeResponse:
        is_error = False
        status_code = 200
        text = ""

        def json(self) -> dict[str, Any]:
            return {
                "model": "qwen2.5-coder:7b",
                "message": {"role": "assistant", "content": json.dumps(expected_payload)},
                "prompt_eval_count": 420,
                "eval_count": 85,
            }

    captured: dict[str, Any] = {}

    def _fake_post(self: httpx.Client, url: str, json: dict[str, Any], **kwargs: Any) -> Any:
        captured["url"] = url
        captured["body"] = json
        return _FakeResponse()

    monkeypatch.setattr(httpx.Client, "post", _fake_post)

    cfg = TextToSQLSettings(
        llm_provider="ollama",
        llm_model="qwen2.5-coder:7b",
        llm_temperature=0.0,
        ollama_base_url="http://localhost:11434",
    )
    adapter = OllamaLLMAdapter(cfg=cfg)
    res = adapter.generate("Return trip count")

    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["body"]["format"] == "json"
    assert captured["body"]["stream"] is False
    assert res.payload.status == "ok"
    assert "fact_trips" in (res.payload.sql or "")
    assert res.metadata.provider == "ollama"
    assert res.metadata.prompt_tokens == 420
    assert res.metadata.completion_tokens == 85
    assert res.metadata.estimated_cost_usd == 0.0


def test_pareto_frontier_computation() -> None:
    rows = [
        {
            "provider": "gemini",
            "model": "gemini-3.1-flash-lite",
            "status": "ok",
            "execution_accuracy_pct": 85.0,
            "cost_per_1k_queries_usd": 0.20,
            "latency_p50_ms": 1200.0,
        },
        {
            "provider": "gemini",
            "model": "gemini-3-flash-preview",
            "status": "ok",
            "execution_accuracy_pct": 92.0,
            "cost_per_1k_queries_usd": 0.50,
            "latency_p50_ms": 1800.0,
        },
        {
            "provider": "ollama",
            "model": "qwen2.5-coder:7b",
            "status": "ok",
            "execution_accuracy_pct": 78.0,
            "cost_per_1k_queries_usd": 0.00,
            "latency_p50_ms": 2500.0,
        },
        {
            # Strictly dominated by gemini-3.1-flash-lite (lower EX, higher cost, slower)
            "provider": "openai",
            "model": "dominated-model",
            "status": "ok",
            "execution_accuracy_pct": 80.0,
            "cost_per_1k_queries_usd": 3.00,
            "latency_p50_ms": 3000.0,
        },
    ]
    frontier = compute_pareto_frontier(rows)
    assert "gemini/gemini-3.1-flash-lite" in frontier
    assert "gemini/gemini-3-flash-preview" in frontier
    assert "ollama/qwen2.5-coder:7b" in frontier
    assert "openai/dominated-model" not in frontier


def test_run_multimodel_evaluation_oracle(tmp_path: Path) -> None:
    cfg = _create_mini_raw_environment(tmp_path / "mini_db")
    build_star_schema(cfg=cfg)
    res = run_multimodel_evaluation(
        experiment="E",
        benchmark_version="v1",
        split="dev",
        limit=6,
        oracle=True,
        db_path=cfg.duckdb_path,
        output_dir=tmp_path / "out",
    )
    assert (tmp_path / "out" / "v3_multimodel_report.json").is_file()
    assert (tmp_path / "out" / "V3_MULTIMODEL_REPORT.md").is_file()
    assert len(res["models"]) == 3
    assert all(m["status"] == "ok" for m in res["models"])
    assert len(res["pareto_frontier"]) >= 1


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch optional extra [deep] not installed")
def test_pytorch_deep_forecaster_forward_and_predict() -> None:
    import torch

    from ml.forecasting.deep_model import DeepDemandNet, PyTorchDemandForecaster

    net = DeepDemandNet(num_features=len(FEATURE_COLUMNS), hidden_dim=32, num_blocks=2)
    x = torch.randn(16, len(FEATURE_COLUMNS))
    out = net(x)
    assert out.shape == (16,)
    assert torch.isfinite(out).all()

    panel = generate_synthetic_zone_hourly_panel(zone_ids=[132, 161], num_days=21, seed=9)
    valid = panel.filter(panel["lag_168h"].is_not_null())
    split_idx = int(valid.height * 0.8)
    train_df = valid[:split_idx]
    eval_df = valid[split_idx:]

    model = PyTorchDemandForecaster(hidden_dim=32, epochs=10, random_state=9).fit(train_df)
    preds = model.predict(eval_df)
    assert preds.shape == (eval_df.height,)
    assert np.all(np.isfinite(preds))
    assert np.all(preds >= 0.0)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch optional extra [deep] not installed")
def test_three_way_forecast_comparison_writes_report(tmp_path: Path) -> None:
    panel = generate_synthetic_zone_hourly_panel(zone_ids=[132, 161], num_days=28, seed=13)
    report = run_three_way_forecast_comparison(
        panel_df=panel,
        epochs=10,
        output_dir=tmp_path,
    )
    assert (tmp_path / "v3_deep_forecasting_report.json").is_file()
    assert (tmp_path / "V3_DEEP_FORECASTING_REPORT.md").is_file()
    assert len(report["models"]) == 3
    keys = {m["key"] for m in report["models"]}
    assert keys == {"seasonal_naive", "lightgbm", "pytorch_deep"}
