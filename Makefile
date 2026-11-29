.PHONY: setup download-sample download-full download-weather generate-dims verify-raw ingest benchmark-v0 eval-smoke eval-exp-a lint test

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

generate-dims:
	$(PYTHON) -m data.ingestion.generate_dimensions

verify-raw:
	$(PYTHON) -m data.ingestion.verify_raw

ingest:
	$(PYTHON) -m data.preprocessing.build_duckdb

benchmark-v0:
	$(PYTHON) -m evaluation.benchmark.generate_v0

eval-smoke:
	$(PYTHON) -m evaluation.runner --experiment A --split dev --limit 30 --oracle
	$(PYTHON) -m evaluation.runner --experiment B --split dev --limit 30 --oracle
	$(PYTHON) -m evaluation.runner --experiment C --split dev --limit 30 --oracle

eval-exp-a:
	$(PYTHON) -m evaluation.runner --experiment A --split test

eval-exp-b:
	$(PYTHON) -m evaluation.runner --experiment B --split test

eval-exp-c:
	$(PYTHON) -m evaluation.runner --experiment C --split test

lint:
	$(PYTHON) -m ruff check .

test:
	$(PYTHON) -m pytest -v

