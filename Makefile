.PHONY: sync test lint format train evaluate export-serving up down logs simulate-drift

sync:
	uv sync --dev

test:
	uv run pytest -v

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .

train:
	MLFLOW_DISABLE_AGENT_HINT=1 uv run python train.py --experiment-name dengue-weekly-forecasting --device auto

evaluate:
	MLFLOW_DISABLE_AGENT_HINT=1 uv run python scripts/evaluate.py --validate

export-serving:
	MLFLOW_DISABLE_AGENT_HINT=1 uv run python scripts/export_serving_model.py --output models/mlflow_serving_model

up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f

simulate-drift:
	uv run python scripts/simulate_traffic.py --baseline 90 --drift 90 --delay 0.22

drift-check:
	MLFLOW_DISABLE_AGENT_HINT=1 uv run python scripts/continual_pipeline.py --check-only --api-url http://localhost:8000

continual-run:
	MLFLOW_DISABLE_AGENT_HINT=1 uv run python scripts/continual_pipeline.py --ingestion-source auto --api-url http://localhost:8000
