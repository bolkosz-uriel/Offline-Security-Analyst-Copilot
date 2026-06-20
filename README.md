# Offline Security Analyst Copilot

A local, offline-first AI log analyzer. It ingests diverse log formats, normalizes
them into a single analytical store (DuckDB), and acts as a full incident-response
copilot: anomaly detection (Isolation Forest + ONNX Runtime), attack-pattern
clustering (HDBSCAN), local LLM summarization (Ollama), and PDF reporting, with a
FastAPI backend, a Streamlit UI, and a Docker Compose stack.

This repository implements the full roadmap: **Milestone 1: Foundational
Ingestion & Normalization**, **Milestone 2: Core Anomaly Detection** (Isolation
Forest -> ONNX -> ONNX Runtime inference), **Milestone 3: Attack-Pattern
Clustering** (HDBSCAN over anomalous windows), **Milestone 4: Local LLM
Summarization** (Ollama structured outputs), and **Milestone 5: Reporting &
Final Polish** (PDF export of enriched incidents).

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

## Features (Milestone 4)

- **Local LLM incident summarization** via [Ollama](https://ollama.com/) using
  **structured outputs**: the JSON schema derived from the Pydantic
  `IncidentReportSchema` is passed to the model as the `format` constraint, so the
  model is grammatically forced to emit conforming JSON, which we validate back
  into the schema.
- A small SLM (default `llama3.2:1b`, configurable via `SA_OLLAMA_MODEL`) keeps
  the analysis offline and CPU-friendly. The resolved device is honored — CPU is
  forced when no GPU is present.
- `IncidentReportSchema` captures `title`, `summary`, `severity`, `confidence`,
  `attack_chain_timeline`, and `remediation_steps`. Severity/confidence are
  coerced leniently so small models' cosmetic quirks (e.g. `"High"`, `confidence:
  95`) don't fail the whole report; structural errors still raise.
- `POST /api/v1/incidents/{cluster_label}/analyze` gathers a cluster's log
  evidence, calls the LLM, and **persists** the enriched analysis into the
  `incidents` table (idempotently). It never crashes when Ollama is down:
  `404` (unknown cluster), `503` (Ollama unreachable, with guidance), `502`
  (model returned an invalid report).

## Features (Milestone 5)

- **Professional PDF reports** (ReportLab) rendered from an enriched incident:
  severity/confidence header band, executive summary, numbered attack-chain
  timeline, remediation steps, and a member-anomalies evidence table.
- `GET /api/v1/export-report/{cluster_label}` fetches the analyzed incident and
  streams back the PDF as a download. Returns `404` with guidance if the cluster
  hasn't been analyzed yet. Reports are written under `settings.reports_dir`
  (`./reports`, git-ignored).

## Requirements

- Python 3.11+
- [Poetry](https://python-poetry.org/) (recommended) — or plain `pip`.
- (Optional, for live LLM summaries) [Ollama](https://ollama.com/) running
  locally with a small model pulled.
- (Optional, for the web UI) Streamlit — its dependencies live in
  `ui/requirements.txt`, not in `pyproject.toml`.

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

Prefer plain `pip`? Install the package (the `src/` layout is handled by the
`poetry-core` build backend):

```bash
pip install .          # add  .[gpu]  or  .[directml]  for GPU runtimes
```

If you instead run straight from a source checkout without installing the
package (e.g. a bare virtualenv), set `PYTHONPATH=src` so `security_analyzer`
is importable, for example `PYTHONPATH=src uvicorn security_analyzer.main:app`.
(`poetry install` / `pip install .` make this unnecessary, and `pytest` already
sets it via `pyproject.toml`.)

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

## Web UI (Streamlit)

A Streamlit dashboard (`ui/app.py`) provides health, ingestion, normalized-log
browsing, and incident views on top of the API. Its dependencies are pinned in
`ui/requirements.txt` (kept separate from `pyproject.toml`):

```bash
pip install -r ui/requirements.txt
streamlit run ui/app.py
```

The UI serves on `http://127.0.0.1:8501` and talks to the API at
`http://127.0.0.1:8000` by default; point it elsewhere with the `API_BASE_URL`
environment variable.

## Docker

A `docker compose` stack runs the API, the Streamlit UI, and an Ollama service
together:

```bash
docker compose up --build
#   API -> http://localhost:8000  (docs at /docs)
#   UI  -> http://localhost:8501
#   Ollama -> http://localhost:11434
```

The first time, pull a model into the bundled Ollama service so summarization
works:

```bash
docker compose exec ollama ollama pull llama3.2:1b
```

The DuckDB database and pulled models persist in named volumes; drop raw logs
into `./data` (mounted into the API container) to ingest them.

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

## Incident summarization with a local LLM (Milestone 4)

The analyzer enriches each clustered attack pattern into a human-readable
incident using a **local** LLM through Ollama. No data leaves the machine.

### Install Ollama and pull a small model (one-time)

```bash
# Install Ollama from https://ollama.com/download (or `winget install Ollama.Ollama`).
# Then pull a small, CPU-friendly model:
ollama pull llama3.2:1b      # ~1.3 GB; the default model
# Ollama serves on http://127.0.0.1:11434 by default.
```

### Analyze a cluster

```bash
# After clustering (Milestone 3), enrich a cluster by its label (e.g. 1):
curl -X POST http://127.0.0.1:8000/api/v1/incidents/1/analyze
```

This returns (and persists) a structured report: `title`, `summary`, `severity`,
`confidence`, `attack_chain_timeline`, and `remediation_steps`. If Ollama is not
running, you get a clean `503` telling you to start Ollama / pull a model — the
service never crashes.

## Exporting a PDF report (Milestone 5)

Once a cluster has been analyzed, export a polished PDF:

```bash
# Downloads incident_cluster_1.pdf (written under ./reports as well).
curl -L http://127.0.0.1:8000/api/v1/export-report/1 -o incident.pdf
```

If the cluster hasn't been analyzed yet, the endpoint returns a helpful `404`
asking you to run `/analyze` first.

### End-to-end (offline)

```bash
curl -X POST http://127.0.0.1:8000/api/v1/ingest -d '{}' -H 'Content-Type: application/json'
python -m security_analyzer.ml_pipeline.train
curl -X POST http://127.0.0.1:8000/api/v1/cluster
curl -X POST http://127.0.0.1:8000/api/v1/incidents/1/analyze      # needs Ollama
curl -L  http://127.0.0.1:8000/api/v1/export-report/1 -o incident.pdf
```

## Configuration

Settings are read from environment variables (prefix `SA_`) or a `.env` file:

| Setting          | Env var          | Default                     | Description                          |
| ---------------- | ---------------- | --------------------------- | ------------------------------------ |
| `database_path`  | `SA_DATABASE_PATH` | `./security_analyzer.duckdb` | DuckDB file location.                |
| `log_dir`        | `SA_LOG_DIR`     | `./data`                    | Default directory to ingest.         |
| `reports_dir`    | `SA_REPORTS_DIR` | `./reports`                 | Where generated PDF reports are saved. |
| `device`         | `SA_DEVICE`      | `auto`                      | Compute device: `auto`, `cpu`, `gpu`. |
| `ollama_model`   | `SA_OLLAMA_MODEL` | `llama3.2:1b`              | Ollama model tag for summarization.  |
| `ollama_host`    | `SA_OLLAMA_HOST` | `http://127.0.0.1:11434`    | Ollama server URL.                   |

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
  llm_integration/   Ollama structured-output incident summarization (M4)
  reporting/         PDF incident report rendering (M5)
  api/v1/routes/     ingest, logs, predict, incidents/cluster/analyze, export-report routers
  utils/             logging + hardware detection
ui/                  Streamlit dashboard (app.py, requirements.txt, Dockerfile)
data/                sample logs
models/              trained ML artifacts (generated)
reports/             generated PDF reports (generated)
tests/               unit + integration tests
Dockerfile           API container image
docker-compose.yml   API + Streamlit UI + Ollama stack
```

## Testing

The suite has 39 unit + integration tests. `pytest` adds `src/` to the path
automatically (via `pyproject.toml`), so no extra setup is needed:

```bash
poetry run pytest
# or, in an activated environment:
pytest
```

## Roadmap

- **M1 (done)**: Ingestion & normalization.
- **M2 (done)**: Feature engineering in DuckDB + Isolation Forest -> ONNX inference.
- **M3 (done)**: HDBSCAN clustering of anomalies into attack patterns.
- **M4 (done)**: Local LLM (Ollama) structured-output incident summaries.
- **M5 (done)**: PDF reporting of enriched incidents + Streamlit UI + containerization.
