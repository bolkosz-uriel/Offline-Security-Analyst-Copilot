# Offline Security Analyst Copilot

A local, offline-first AI log analyzer. It ingests diverse log formats, normalizes
them into a single analytical store (DuckDB), and is designed to grow into a full
incident-response copilot: anomaly detection (Isolation Forest + ONNX Runtime),
attack-pattern clustering (HDBSCAN), local LLM summarization (Ollama), and PDF
reporting.

This repository currently implements **Milestone 1: Foundational Ingestion &
Normalization**, **Milestone 2: Core Anomaly Detection** (Isolation Forest ->
ONNX -> ONNX Runtime inference), and **Milestone 3: Attack-Pattern Clustering**
(HDBSCAN over anomalous windows), plus the full modular scaffold and stubs for
later milestones.

## Features (Milestone 1)

- Recursive log discovery with type classification (syslog / auth / JSON).
- Parsers for RFC 5424 syslog (with a BSD/RFC 3164 fallback), JSON-lines, and
  authentication logs (extracts user, source IP, success/failure).
- Normalization into core Pydantic models and storage in DuckDB.
- FastAPI service with `/health`, `/api/v1/ingest`, and `/api/v1/logs`.
- Hardware-aware compute: auto-detects CPU vs GPU, with a manual override.

## Features (Milestone 2)

- DuckDB SQL feature engineering: one numeric row per `(hostname, hour)` window
  (event counts, failed/successful auth, distinct source IPs, error/warning
  counts).
- Isolation Forest training (scikit-learn) exported to ONNX via `skl2onnx`.
- ONNX Runtime inference wired to the resolved device, so it runs on GPU when
  available and falls back to CPU otherwise.
- `POST /api/v1/predict-anomaly` endpoint returning a normalized anomaly score.

## Features (Milestone 3)

- Density-based clustering of anomalous `(hostname, hour)` windows into *attack
  patterns* using **`sklearn.cluster.HDBSCAN`** (label `-1` = noise/outliers).
- **Clustering library choice:** we use scikit-learn's built-in HDBSCAN rather
  than the standalone [`hdbscan`](https://pypi.org/project/hdbscan/) PyPI
  package. The standalone package needs a C/Cython build toolchain and has no
  reliable Python 3.14 wheel, which would break the offline-first,
  install-anywhere goal. scikit-learn's implementation is already a dependency,
  so Milestone 3 adds **no new packages**.
- End-to-end flow (`run_clustering`): build feature windows -> score with the
  Isolation Forest -> persist flagged windows to `anomalies` -> cluster the
  anomalous windows -> write groups to `clusters` with a generated description
  and stamp each anomaly with its `cluster_id`. The run is idempotent.
- Robust to tiny inputs: fewer samples than `min_cluster_size` returns all-noise
  instead of crashing.
- `POST /api/v1/cluster` triggers the flow; `GET /api/v1/incidents` returns the
  anomalies grouped by cluster (label, description, count, member anomalies).

### Usage (Milestone 3)

```bash
# 1. Ingest logs and train the anomaly model (Milestones 1-2).
curl -X POST http://127.0.0.1:8000/api/v1/ingest -H 'Content-Type: application/json' -d '{}'
python -m security_analyzer.ml_pipeline.train

# 2. Run clustering, then read the incidents.
curl -X POST http://127.0.0.1:8000/api/v1/cluster
curl http://127.0.0.1:8000/api/v1/incidents
```

## Requirements

- Python 3.11+
- [Poetry](https://python-poetry.org/)

## Setup

```bash
poetry install
```

GPU acceleration for the later ML milestones is optional:

```bash
# NVIDIA / CUDA (Linux or Windows)
poetry install -E gpu

# Windows DirectML
poetry install -E directml
```

## Running

```bash
poetry run security-analyzer
# or
poetry run uvicorn security_analyzer.main:app --reload
```

Then:

- Health + resolved device: `GET http://127.0.0.1:8000/health`
- Ingest the bundled samples: `POST http://127.0.0.1:8000/api/v1/ingest` with body
  `{}` (uses the default `data/` directory) or `{"directory": "/path/to/logs"}`.
- Query normalized logs: `GET http://127.0.0.1:8000/api/v1/logs`

Interactive API docs are available at `http://127.0.0.1:8000/docs`.

## Anomaly detection (Milestone 2)

The anomaly pipeline turns normalized logs into a numeric feature matrix
(aggregated per `(hostname, hour)` window in DuckDB), trains an Isolation Forest,
and exports it to ONNX for hardware-aware inference via ONNX Runtime.

### Train the model

```bash
# Trains on whatever is already ingested; if the store is empty it first
# ingests the bundled data/ directory, then writes models/isolation_forest.onnx
# plus a feature-column sidecar (models/isolation_forest.meta.json).
poetry run python -m security_analyzer.ml_pipeline.train
```

### Predict

`POST /api/v1/predict-anomaly` scores a single feature vector. The `features`
field accepts either an ordered list (matching the feature columns) or a mapping
keyed by feature name (missing names default to `0`):

```bash
# Ordered list: [total_events, failed_auth_count, success_auth_count,
#                distinct_source_ips, error_count, warning_count]
curl -X POST http://127.0.0.1:8000/api/v1/predict-anomaly \
  -H "Content-Type: application/json" \
  -d '{"features": [500, 480, 1, 300, 200, 50]}'

# or keyed by name
curl -X POST http://127.0.0.1:8000/api/v1/predict-anomaly \
  -H "Content-Type: application/json" \
  -d '{"features": {"failed_auth_count": 480, "distinct_source_ips": 300}}'
```

Response:

```json
{ "anomaly_score": 0.87, "is_anomaly": true, "device": "cpu" }
```

`anomaly_score` is normalized to `[0, 1]` where higher means more anomalous
(`0.5` is the Isolation Forest decision boundary). The available feature names
are also served at `GET /api/v1/predict-anomaly/features`. If the model has not
been trained yet, the endpoint returns `503` with a helpful message instead of
crashing.

## Configuration

Settings are read from environment variables (prefix `SA_`) or a `.env` file:

| Setting          | Env var          | Default                     | Description                          |
| ---------------- | ---------------- | --------------------------- | ------------------------------------ |
| `database_path`  | `SA_DATABASE_PATH` | `./security_analyzer.duckdb` | DuckDB file location.                |
| `log_dir`        | `SA_LOG_DIR`     | `./data`                    | Default directory to ingest.         |
| `device`         | `SA_DEVICE`      | `auto`                      | Compute device: `auto`, `cpu`, `gpu`. |

### CPU / GPU selection

`device=auto` resolves to a GPU execution path when ONNX Runtime reports a GPU
provider (CUDA / DirectML / ROCm), otherwise CPU. Force a device with
`SA_DEVICE=cpu` or `SA_DEVICE=gpu`. The resolved device is reported by `/health`
and logged at startup. Milestone 1 only reports the device; ONNX inference and
Ollama consume it in later milestones.

## Project structure

```
src/security_analyzer/
  main.py            FastAPI entry point (startup DB init, device detection)
  config.py          Settings (Pydantic)
  database.py        DuckDB connection + schema
  models/            Core Pydantic models (RawLog, ParsedLog, Anomaly, Cluster, Incident)
  schemas/           API request/response models
  ingestion/         scanner, parsers, pipeline
  normalization/     parsed-record -> standardized schema
  ml_pipeline/       features + Isolation Forest training/ONNX inference (M2); HDBSCAN clustering (M3)
  llm_integration/   Ollama integration (stub)
  api/v1/routes/     ingest, logs, predict, incidents/cluster routers
  utils/             logging + hardware detection
data/                sample logs
models/              trained ML artifacts (later)
reports/             generated PDF reports (later)
tests/               unit + integration tests
```

## Testing

```bash
poetry run pytest
```

## Roadmap

- **M1 (done)**: Ingestion & normalization.
- **M2 (done)**: Feature engineering in DuckDB + Isolation Forest -> ONNX inference.
- **M3 (done)**: HDBSCAN clustering of anomalies into attack patterns.
- **M4**: Local LLM (Ollama) structured-output incident summaries.
- **M5**: PDF reporting + simple UI + containerization.
