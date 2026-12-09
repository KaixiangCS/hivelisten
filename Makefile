PY = .venv/bin/python

.PHONY: setup data prepare experiments export-experiments train test lint mlflow serve ui reference simulate incident docker

setup:
	python3.11 -m venv .venv
	$(PY) -m pip install -r requirements.txt

prepare:
	$(PY) -m pipelines.prepare

experiments:
	$(PY) -m pipelines.experiments

export-experiments:
	$(PY) -m scripts.export_mlflow

train:
	$(PY) -m pipelines.train

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .

mlflow:
	$(PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db

data:
	bash scripts/download_data.sh
	bash scripts/unpack_data.sh

serve:
	$(PY) -m uvicorn src.serving.app:app --port 8000

ui:
	$(PY) -m streamlit run src/serving/ui.py

reference:
	$(PY) -m pipelines.reference

simulate:
	$(PY) -m src.monitoring.simulate 0

incident:
	$(PY) -m src.monitoring.simulate 12

docker:
	docker compose up --build
