# Offline Security Analyst Copilot

A local, offline-first AI log analyzer. It ingests diverse log formats, normalizes
them into a single analytical store (DuckDB), and is designed to grow into a full
incident-response copilot: anomaly detection (Isolation Forest + ONNX Runtime),
attack-pattern clustering (HDBSCAN), local LLM summarization (Ollama), and PDF
reporting.

This repository currently implements **Milestone 1: Foundational Ingestion &
Normalization**, plus the full modular scaffold and stubs for later milestones.

## Features (Milestone 1)

- Recursive log discovery with type classification (syslog / auth / JSON).
- Parsers for RFC 5424 syslog (with a BSD/RFC 3164 fallback), JSON-lines, and
  authentication logs (extracts user, source IP, success/failure).
- Normalization into core Pydantic models and storage in DuckDB.
- FastAPI service with `/health`, `/api/v1/ingest`, and `/api/v1/logs`.
- Hardware-aware compute: auto-detects CPU vs GPU, with a manual override.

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
  ml_pipeline/       anomaly detection + clustering (stubs)
  llm_integration/   Ollama integration (stub)
  api/v1/routes/     ingest, logs, incidents routers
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
- **M2**: Feature engineering in DuckDB + Isolation Forest -> ONNX inference.
- **M3**: HDBSCAN clustering of anomalies.
- **M4**: Local LLM (Ollama) structured-output incident summaries.
- **M5**: PDF reporting + simple UI + containerization.
