# Indonesia Dengue MLOps

End-to-end MLOps platform for weekly dengue outbreak forecasting across all 38 Indonesian provinces. The system combines multi-source epidemiological, climate, and demographic ingestion with DVC data versioning, MLflow experiment tracking and registry promotion, horizontally scaled model serving behind Nginx, and live drift/latency observability with Prometheus and Grafana.

## Architecture

```mermaid
flowchart LR
    subgraph Data["1. Data & Feature Pipeline (DVC)"]
        SKDR["Kemenkes SKDR PDFs\n(PyMuPDF / OCR)"] --> MERGE["Feature Matrix\n21 Lag & Climate Features"]
        ERA5["Copernicus ERA5-Land\n(Hourly NetCDF)"] --> MERGE
        BPS["BPS Population Census\n(38 Provinces)"] --> MERGE
    end

    subgraph Train["2. Training & Quality Gate (MLflow)"]
        MERGE --> SUITE["6-Model Sweep\n(Baseline, Ridge, Ensemble, PyTorch)"]
        SUITE --> GATE{"SLA Quality Gate\nR2 >= 0.80 & MAE <= 25.0"}
        GATE -- "PASSED" --> REG["MLflow Registry\n(@champion / Staging)"]
    end

    subgraph Serve["3. Production Serving"]
        REG --> API["FastAPI Service\n(:8000, /v1/*)"]
        REG --> REPLICAS["MLflow Serving x3\n(Nginx LB :8080)"]
    end

    subgraph Obs["4. Observability"]
        API --> PROM["Prometheus (:9090)\nDNS SD 5s Scrape"]
        REPLICAS --> PROM
        PROM --> GRAF["Grafana (:3000)\nLatency, PSI Drift & CPU/RAM"]
    end
```

## Key Features

- **Multi-Source Ingestion:**
  - **SKDR Surveillance:** Downloads weekly Indonesian Ministry of Health (Kemenkes) SKDR PDF bulletins, locates dengue chart pages, parses vector text layers with layout masking, falls back to OCR when needed, and validates all 38 provinces.
  - **ERA5-Land Climate:** Fetches hourly Copernicus CDS reanalysis data (`2m_temperature`, `2m_dewpoint_temperature`, `surface_pressure`, `10m_u/v_component_of_wind`, `total_precipitation`), derives relative humidity (Magnus formula) and wind speed, and aligns weekly aggregations to ISO epidemiological weeks.
  - **BPS Population:** Ingests provincial census figures for incidence normalization (cases per 100,000 population).
- **Leakage-Free Modeling & Quality Gate:** Chronological train/validation/test splits (`4,218` weekly province records across 38 provinces), multi-model experiment tracking in MLflow, and automated SLA gating (`R² >= 0.80`, `MAE <= 25.0`, `RMSE <= 45.0`, `WAPE <= 25.0%`).
- **Dual Serving Architecture:**
  - **FastAPI Service (`:8000`):** Single and batch inference (`/v1/predict`, `/v1/predict/batch`), ground-truth feedback ingestion (`/v1/feedback`), MLflow connectivity probe (`/v1/mlflow/status`), and Prometheus `/metrics`.
  - **Horizontally Scaled MLflow Serving (`:8080`):** 3 replicated MLflow PyFunc containers behind an Nginx reverse proxy using Docker embedded DNS (`127.0.0.11`) for zero-downtime live scaling (`--scale mlflow-serving=5`).
- **Live Drift & Performance Observability:** Custom `/metrics` middleware computing inference latency histograms (`p50`/`p95`), rolling MAE, feature/prediction Population Stability Index (`PSI`), and container CPU/memory usage, auto-provisioned into Grafana.

## Model Benchmark

Trained and evaluated chronologically (`Train: 1,824` | `Val: 988` | `Holdout Test: 1,406` rows):

| Run Name | Val MAE | Val RMSE | Val R² | Test MAE | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `run_01_baseline_lag1` | 16.94 | 37.14 | 0.9622 | 13.80 | 0.9544 |
| `run_02_ridge_alpha_0_1` | 18.44 | 35.12 | 0.9662 | 15.50 | 0.9636 |
| `run_03_ridge_alpha_1_0` | 18.44 | 35.12 | 0.9662 | 15.50 | 0.9636 |
| `run_04_ridge_alpha_10_0` | 18.44 | 35.12 | 0.9662 | 15.52 | 0.9635 |
| **`run_05_gradient_ensemble` (Champion)** | **16.26** | **32.88** | **0.9704** | **13.67** | **0.9658** |
| `run_06_pytorch_temporal_mlp` | 19.15 | 36.20 | 0.9641 | 15.72 | 0.9603 |

Holdout SLA evaluation for the Champion model (`EnsembleGradientRegressor`):
- **R²:** `0.9658` (threshold `>= 0.80`)
- **MAE:** `13.666` cases (threshold `<= 25.0`)
- **RMSE:** `29.157` cases (threshold `<= 45.0`)
- **WAPE:** `13.97%` (threshold `<= 25.0%`)

## Prerequisites

- Python 3.12+ and [`uv`](https://docs.astral.sh/uv/) (local development & training)
- Docker & Docker Compose (full orchestrated stack)

## Quick Start

### 1. Local Development

```bash
# Install dependencies
uv sync --dev

# Copy environment template (only needed if refreshing live BPS census data)
cp .env.example .env

# Run linter, formatter check, and unit tests
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

### 2. Full Stack with Docker Compose

Start MLflow Tracking Server, FastAPI Inference API, 3x MLflow Serving replicas + Nginx load balancer, Prometheus, and Grafana:

```bash
docker compose up -d --build
```

Verify running services:

```bash
docker compose ps
curl -s http://localhost:8000/health
curl -s http://localhost:8080/ping
```

#### Service Endpoints

| Service | URL | Notes |
| :--- | :--- | :--- |
| Inference Console UI & API | `http://localhost:8000` | Interactive Cobalt UI at `/` & Swagger UI at `/docs` |
| MLflow Model Serving (Nginx LB) | `http://localhost:8080` | Distributes across 3 replicas |
| MLflow Tracking & Registry UI | `http://localhost:5000` | Experiment runs & model versions |
| Prometheus | `http://localhost:9090` | 5s DNS-SD multi-replica scraping |
| Grafana | `http://localhost:3000` | Auto-provisioned dashboard (`admin` / `admin`) |

Stop all services while preserving persistent volumes:

```bash
docker compose down
```

## API Reference

### FastAPI Service (`:8000`)

- `GET /` — Interactive Cobalt Inference Console (single forecast, 38-province sweep, feedback & drift)
- `GET /health` — Service health and active champion model version
- `GET /v1/model/info` — Champion metadata, feature list, and evaluation metrics
- `GET /v1/provinces` — Latest baseline payloads across all 38 Indonesian provinces
- `POST /v1/predict` — Single province weekly dengue case forecast
- `POST /v1/predict/batch` — Multi-province batch forecast
- `POST /v1/feedback` — Submit ground-truth cases to track rolling MAE
- `GET /v1/monitoring/performance` — Current rolling MAE, RMSE, and alert status
- `GET /v1/monitoring/continual-status` — Latest scheduled drift & continual learning audit report
- `POST /v1/model/reload` — Hot-reload active champion weights from registry without downtime
- `GET /v1/mlflow/status` — Probe MLflow Tracking Server connectivity
- `GET /metrics` — Prometheus metrics exposition

Example single prediction:

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "province": "JAWA BARAT",
    "year": 2026,
    "week": 14,
    "cases_lag_1": 650.0,
    "cases_lag_2": 620.0,
    "cases_lag_3": 580.0,
    "cases_lag_4": 510.0,
    "cases_roll_mean_4w": 590.0,
    "cases_roll_std_4w": 52.0,
    "incidence_lag_1": 1.29,
    "incidence_lag_2": 1.23,
    "temp_mean_lag_1": 26.8,
    "temp_mean_lag_2": 26.9,
    "temp_roll_mean_4w": 26.8,
    "humidity_mean_lag_1": 82.0,
    "humidity_mean_lag_2": 81.5,
    "humidity_roll_mean_4w": 82.0,
    "rainfall_sum_lag_1": 110.5,
    "rainfall_sum_lag_2": 95.0,
    "rainfall_roll_sum_4w": 360.0,
    "wind_speed_lag_1": 2.1,
    "sin_week": 0.99,
    "cos_week": 0.12,
    "population": 50340000.0
  }'
```

### Load-Balanced MLflow Serving (`:8080`) & Dynamic Scaling

```bash
# Score 21-feature vector via Nginx load balancer
curl -X POST http://localhost:8080/invocations \
  -H "Content-Type: application/json" \
  -d '{
    "inputs": [[
      57.0, 60.0, 60.0, 70.0, 63.0, 7.04, 1.0345, 1.0889,
      26.29, 26.34, 26.3, 85.9, 86.3, 86.47, 86.6, 85.5,
      351.3, 2.68, 0.5681, 0.823, 5510000.0
    ]]
  }'

# Live horizontal scaling without downtime
docker compose up -d --scale mlflow-serving=5
docker compose ps mlflow-serving
```

## Observability & Drift Simulation

Simulate a two-phase workload (90 normal baseline requests followed by 90 drifted requests with climate anomalies and surging lag cases) against the 3-replica cluster:

```bash
uv run python scripts/simulate_traffic.py --baseline 90 --drift 90 --delay 0.22
```

Open Grafana (`http://localhost:3000`) to inspect:
- Request throughput (`dengue_prediction_requests_total`) & error rate
- `p50` / `p95` inference latency (`dengue_prediction_latency_seconds_bucket`)
- Live covariate & prediction PSI drift (`dengue_feature_drift_psi`, `dengue_prediction_drift_psi`)
- Per-replica CPU & resident memory (`process_cpu_seconds_total`, `process_resident_memory_bytes`)

## Scheduled Ingestion & Closed-Loop Continual Learning

Weekly epidemiological ingestion, drift detection, and continual retraining follow a hybrid multi-signal policy (`scripts/continual_pipeline.py` & `src/dengue_mlops/monitoring/continual.py`):

1. **Scheduled Real Ingestion (`--ingestion-source auto`):** Checks for newly released weekly Kemenkes SKDR PDFs (`scripts/download_skdr.py`) and extracts 38-province counts via PDF text/OCR (`scripts/build_dengue_dataset.py`), refreshes BPS census population when `BPS_API_KEY` is configured (`scripts/fetch_population.py`), updates/aligns ERA5-Land weather (`scripts/fetch_weather.py --skip-existing`), rebuilds `data/features/features.csv`, and refreshes `config/province_baselines.json`. Falls back gracefully if optional OCR extras or CDS credentials are absent.
2. **Multi-Signal Drift Assessment:** Compares the trailing 12-week window (`456` province-week rows) against the training reference distribution:
   - **Covariate Drift:** `PSI < 0.10` healthy, `0.10 <= PSI < 0.25` moderate warning, `PSI >= 0.25` (or `>= 20%` of features shifted) triggers retraining.
   - **Prediction Drift:** Output distribution `PSI >= 0.25` triggers retraining.
   - **Concept Drift:** Live `/v1/monitoring/performance` `alert_triggered` (`rolling_mae` degradation `> 20%`).
   - **Cadence Safety Net:** Forces periodic refresh if the active champion exceeds `30` days.
3. **Champion-Challenger Gate & Safe Rollback:** Trains the 6-model MLflow challenger suite, validates SLA thresholds (`R² >= 0.80`, `MAE <= 25.0`, `RMSE <= 45.0`, `WAPE <= 25.0%`) and non-regression against the incumbent champion (`max_mae_regression <= 0.25`). On pass, promotes to MLflow `Staging`/`@champion`, exports `models/mlflow_serving_model`, and calls `POST /v1/model/reload`; on failure, automatically rolls back to the incumbent champion.

Automation schedules:
- **GitHub Actions Cron:** [`.github/workflows/scheduled-continual-learning.yaml`](.github/workflows/scheduled-continual-learning.yaml) runs every Monday at `02:00 UTC` (`09:00 WIB`).
- **Linux Cron / Interval Daemon:** [`deploy/cron/dengue-continual.cron`](deploy/cron/dengue-continual.cron) and `uv run python scripts/run_scheduler.py`.

```bash
# Run drift & trigger check only (no mutation)
uv run python scripts/continual_pipeline.py --check-only --api-url http://localhost:8000

# Execute full scheduled cycle (SKDR + BPS + ERA5 ingestion -> features -> drift check -> conditional retrain)
uv run python scripts/continual_pipeline.py --ingestion-source auto --api-url http://localhost:8000

# Train full 6-model sweep & register champion in MLflow manually
uv run python train.py --experiment-name dengue-weekly-forecasting --device auto

# Evaluate champion against SLA thresholds & promote to Staging
uv run python scripts/evaluate.py --validate --promote-staging

# Verify Production inference readiness and latency
uv run python scripts/verify_inference.py
```

Or use the included `Makefile` targets (`make test`, `make lint`, `make train`, `make evaluate`, `make drift-check`, `make continual-run`, `make up`, `make down`, `make simulate-drift`).

## Project Structure

```text
indonesia-dengue-mlops/
├── .github/workflows/       # CI & end-to-end MLOps pipeline workflows
├── config/                  # Base project & threshold configuration
├── data/                    # DVC-managed raw, interim, processed & feature datasets
├── deploy/
│   ├── grafana/             # Auto-provisioned datasource & observability dashboard
│   ├── nginx/               # Reverse proxy & Docker DNS load balancer config
│   └── prometheus/          # Multi-replica DNS-SD scrape config
├── models/
│   ├── checkpoints/         # Model experiment checkpoints
│   └── registry/            # Champion model, metadata & stage transition audit log
├── notebooks/               # Exploratory data analysis & experiment notebooks
├── scripts/                 # Ingestion, feature build, training, evaluation & traffic sim
├── src/dengue_mlops/
│   ├── common/              # Shared config & constants
│   ├── features/            # Lag, rolling window & seasonality feature engineering
│   ├── ingestion/           # SKDR PDF/OCR, ERA5-Land weather & BPS population pipelines
│   ├── modeling/            # Models, dataset splitters, MLflow wrapper & quality gate
│   ├── monitoring/          # PSI drift detector, performance monitor & Prometheus metrics
│   ├── serving/             # FastAPI app & Pydantic schemas
│   └── utils/               # Utility helpers
├── tests/                   # Unit & integration test suite (67 tests)
├── Dockerfile               # FastAPI production image
├── Dockerfile.mlflow        # MLflow Tracking & Registry server image
├── Dockerfile.mlflow-serving# Standalone MLflow PyFunc + /metrics serving image
├── docker-compose.yaml      # Orchestrated multi-service stack
├── dvc.yaml                 # Reproducible DVC pipeline stages
├── Makefile                 # Common developer & operational shortcuts
├── pyproject.toml           # Project dependencies & tool config (uv, Ruff, Pytest)
└── train.py                 # Training suite entrypoint
```

## Tech Stack

- **Language & Packaging:** Python 3.12, `uv`, Ruff, Pytest
- **ML & Data:** pandas, scikit-learn, PyTorch, MLflow, DVC
- **Ingestion & Geospatial:** PyMuPDF, pdfplumber, OpenCV, EasyOCR, PaddleOCR, cdsapi, Shapely, GeoPandas, xarray
- **Serving & Load Balancing:** FastAPI, Uvicorn, Pydantic, Nginx
- **Observability & CI/CD:** Prometheus, Grafana, Docker, Docker Compose, GitHub Actions

## License

MIT License
