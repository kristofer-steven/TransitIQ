.PHONY: setup download-sample download-full download-weather download-geo generate-dims verify-raw ingest ingest-spatial train-forecast eval-anomalies benchmark-v0 benchmark-v1 benchmark-v2 eval-smoke eval-ablation eval-exp-a eval-exp-b eval-exp-c eval-exp-d eval-exp-e run-api run-ui up down lint test

PYTHON ?= python

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

download-sample:
	$(PYTHON) -m data.ingestion.download_tlc --mode sample
	$(PYTHON) -m data.ingestion.download_weather
	$(PYTHON) -m data.ingestion.generate_dimensions

download-full:
	$(PYTHON) -m data.ingestion.download_tlc --mode full
	$(PYTHON) -m data.ingestion.download_weather
	$(PYTHON) -m data.ingestion.generate_dimensions

download-weather:
	$(PYTHON) -m data.ingestion.download_weather

download-geo:
	$(PYTHON) -m data.ingestion.download_zones_geo

generate-dims:
	$(PYTHON) -m data.ingestion.generate_dimensions

verify-raw:
	$(PYTHON) -m data.ingestion.verify_raw

ingest:
	$(PYTHON) -m data.preprocessing.build_duckdb

ingest-spatial:
	$(PYTHON) -m data.preprocessing.build_spatial

train-forecast:
	$(PYTHON) -m ml.forecasting.backtest

eval-anomalies:
	$(PYTHON) -m ml.anomaly_detection.evaluate

benchmark-v0:
	$(PYTHON) -m evaluation.benchmark.generate_v0

benchmark-v1:
	$(PYTHON) -m evaluation.benchmark.generate_v1

benchmark-v2:
	$(PYTHON) -m evaluation.benchmark.generate_v2

eval-smoke:
	$(PYTHON) -m evaluation.ablation --benchmark v1 --split dev --limit 30 --oracle

eval-ablation:
	$(PYTHON) -m evaluation.ablation --benchmark v1 --split test

eval-exp-a:
	$(PYTHON) -m evaluation.runner --experiment A --benchmark v1 --split test

eval-exp-b:
	$(PYTHON) -m evaluation.runner --experiment B --benchmark v1 --split test

eval-exp-c:
	$(PYTHON) -m evaluation.runner --experiment C --benchmark v1 --split test

eval-exp-d:
	$(PYTHON) -m evaluation.runner --experiment D --benchmark v1 --split test

eval-exp-e:
	$(PYTHON) -m evaluation.runner --experiment E --benchmark v2 --split test

run-api:
	$(PYTHON) -m uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --reload

run-ui:
	$(PYTHON) -m streamlit run frontend/app.py --server.port 8501

up:
	docker compose up --build -d

down:
	docker compose down

lint:
	$(PYTHON) -m ruff check .

test:
	$(PYTHON) -m pytest -v

