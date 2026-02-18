# Electricity Load Forecasting

A neural network-based electricity demand forecasting system that predicts energy consumption across 24 time horizons (15 to 360 minutes ahead). Built with a full MLOps pipeline including experiment tracking, model registry, containerized deployment, and a REST API for serving predictions.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Docker Compose                        │
│                                                         │
│  ┌─────────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │  Pipeline    │  │  FastAPI     │  │  MLflow UI    │  │
│  │  Container   │→ │  Container   │  │  Container    │  │
│  │             │  │  :8000       │  │  :5000        │  │
│  │  ingest     │  │             │  │              │  │
│  │  preprocess │  │  /predict   │  │  Experiments │  │
│  │  validate   │  │  /health    │  │  Registry    │  │
│  │  features   │  │             │  │              │  │
│  │  split      │  └──────────────┘  └───────────────┘  │
│  │  train      │         ▲                 ▲           │
│  │  evaluate   │         │                 │           │
│  │  register   │         └────────┬────────┘           │
│  └─────────────┘                  │                    │
│                            ┌──────┴──────┐             │
│                            │ Shared Vols │             │
│                            │ mlruns/     │             │
│                            │ mlflow.db   │             │
│                            │ models/     │             │
│                            └─────────────┘             │
└─────────────────────────────────────────────────────────┘
```

## Pipeline

The pipeline runs 8 sequential steps:

1. **Ingest** — Reads raw electricity consumption data (LD2011_2014.txt) and converts to Parquet format
2. **Preprocess** — Cleans data, handles missing values, resamples to 15-minute intervals
3. **Validate** — Checks data quality (nulls, duplicates, value ranges)
4. **Build Features** — Engineers lag features (24–48h lookback), temporal features (hour, day of week, month), and 24 lead targets (15–360 min ahead)
5. **Split** — Time-series aware train/test split (no data leakage)
6. **Train** — Trains a Keras neural network with MLflow experiment tracking (logs parameters, metrics, model artifacts, and scaler)
7. **Evaluate** — Computes test metrics (MAE, MSE, R²) and per-horizon MAE, logged to the same MLflow run
8. **Register** — Registers the trained model in the MLflow Model Registry

## Tech Stack

- **Model:** Keras/TensorFlow neural network (multi-output regression)
- **Experiment Tracking:** MLflow (SQLite backend + local artifact store)
- **API:** FastAPI + Uvicorn
- **Containerization:** Docker + Docker Compose
- **Data Format:** Parquet (via PyArrow)
- **Language:** Python 3.11

## Project Structure

```
Electricity Load Project/
├── Dockerfile              # Pipeline container
├── Dockerfile.api          # API container
├── docker-compose.yml      # Multi-container orchestration
├── .dockerignore
├── .gitignore
├── data/                   # Python scripts + MLflow data
│   ├── ingest.py
│   ├── preprocess.py
│   ├── validate.py
│   ├── build_features.py
│   ├── split_xy.py
│   ├── training_model.py
│   ├── evaluate_model.py
│   ├── register_model.py
│   ├── run_pipeline.py     # Single-command pipeline runner
│   ├── api.py              # FastAPI prediction endpoint
│   ├── predict.py          # Standalone prediction script
│   ├── requirements.txt
│   ├── mlflow.db           # MLflow metadata (generated)
│   └── mlruns/             # MLflow artifacts (generated)
└── src/
    ├── data/
    │   ├── raw/            # Raw dataset (not in repo)
    │   └── processed/      # Generated parquet files
    └── models/             # Trained model + scaler
```

## Getting Started

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- Raw dataset: `LD2011_2014.txt` ([UCI ML Repository](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014))

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/electricity-load-forecasting.git
   cd electricity-load-forecasting
   ```

2. Download the dataset and place it in `src/data/raw/`:
   ```
   src/data/raw/LD2011_2014.txt
   ```

3. Create an empty MLflow database file:
   ```bash
   type nul > data/mlflow.db    # Windows
   touch data/mlflow.db         # Mac/Linux
   ```

4. Run everything with Docker Compose:
   ```bash
   docker-compose up --build
   ```

   This will:
   - Train the model (pipeline container)
   - Start the prediction API on `http://localhost:8000`
   - Start the MLflow UI on `http://localhost:5000`

### Using the API

**Health check:**
```bash
curl http://localhost:8000/health
```

**Get predictions:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [1.23, 4.56, ...]}'
```

**Interactive docs:** Visit `http://localhost:8000/docs` for the Swagger UI.

The `/predict` endpoint accepts a list of feature values and returns electricity demand forecasts for 24 horizons:

```json
{
  "forecast": {
    "15min": 1234.5,
    "30min": 1245.2,
    "45min": 1260.1,
    "...": "...",
    "360min": 1380.7
  }
}
```

## MLflow Tracking

After running the pipeline, visit `http://localhost:5000` to view:

- **Experiments** — Compare training runs with different hyperparameters
- **Metrics** — Training loss, test MAE, MSE, R², and per-horizon MAE curves
- **Artifacts** — Stored model files and scaler for each run
- **Model Registry** — Versioned models with the name `electricity-demand-forecaster`

## Running Without Docker

If you prefer to run locally:

```bash
cd data
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac/Linux
pip install -r requirements.txt

# Run the full pipeline
python run_pipeline.py

# Start the API
uvicorn api:app --host 0.0.0.0 --port 8000

# Start MLflow UI (separate terminal)
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Dataset

**Source:** [UCI Machine Learning Repository — ElectricityLoadDiagrams20112014](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)

The dataset contains electricity consumption data (in kW) from 370 clients, recorded every 15 minutes from 2011 to 2014. The pipeline aggregates this into a single demand signal for forecasting.
