# Offline Security Analyst Copilot

A local, **offline-first AI log analyzer and incident-response copilot**. It ingests
diverse log formats, normalizes them into a single analytical store, detects
anomalies, groups them into attack patterns, and turns each pattern into an
**actionable, structured incident report** — all on your own machine, with no data
ever leaving it.

The analysis is **hybrid**: a deterministic engine computes the hard facts
(indicators of compromise, attack-type classification, a MITRE ATT&CK baseline,
and value-filled remediation), and a **local LLM** (via [Ollama](https://ollama.com/))
narrates and prioritizes them. Because the deterministic layer grounds and
backfills the model, the output stays specific and useful even with small,
CPU-friendly models on a laptop — and scales up in quality when you point it at a
larger model on a GPU.

---

## What it does

Given a directory of raw logs, the copilot:

1. **Ingests & normalizes** heterogeneous logs (syslog, auth logs, JSON app logs)
   into a unified schema stored in [DuckDB](https://duckdb.org/).
2. **Detects anomalies** by aggregating events into per-`(host, hour)` windows and
   scoring them with an Isolation Forest exported to ONNX for hardware-aware
   inference.
3. **Clusters** the anomalous windows into *attack patterns* with HDBSCAN.
4. **Analyzes** each pattern into a structured incident report: an executive
   summary, severity & confidence, MITRE ATT&CK techniques, a reconstructed attack
   chain, indicators of compromise (IOCs), and prioritized remediation.
5. **Reports** the enriched incident as a professional PDF.

It ships with a **FastAPI** backend, a **Streamlit** dashboard, and a **Docker
Compose** stack (API + UI + Ollama).

### Key features

- **Truly offline.** DuckDB, ONNX Runtime, and a local Ollama model mean no
  network calls and no data exfiltration.
- **Hybrid, actionable analysis.** Deterministic IOC extraction + attack-type
  classification + MITRE baseline are fused with an LLM report. Weak or missing
  model output is automatically backfilled by the deterministic layer, and any LLM
  prose that cites IPs not present in the cluster's real evidence is treated as
  ungrounded and replaced — so reports stay specific and trustworthy.
- **Small-LLM friendly.** Compact, fact-grounded prompts keep the analysis cheap
  enough to run on a CPU-only laptop, while remaining schema-constrained.
- **Pick your model.** Choose any locally pulled Ollama model from the UI (or via
  configuration) per analysis.
- **Hardware-aware.** Auto-detects a GPU execution provider (CUDA / DirectML /
  ROCm / TensorRT / MIGraphX) and falls back cleanly to CPU.
- **Resilient API.** Endpoints return helpful `4xx`/`5xx` responses (e.g. when the
  model isn't trained or Ollama is down) instead of crashing.
- **Rich UI.** A navigable dashboard with system health, ingestion, log browsing,
  and a full incident view (severity, MITRE chips, IOC panel, a visual attack
  path, prioritized remediation, a live progress bar, and PDF export).

---

## Screenshots

**Overview** — system health, the resolved compute device, and the analysis-model picker.

![Overview](docs/screenshots/overview.png)

**Incident analysis** — severity & confidence, MITRE ATT&CK techniques, and the deterministic indicators (IOCs) panel.

![Incident analysis](docs/screenshots/incident_analysis.png)

**Prioritized remediation** — notable evidence, the reconstructed attack path, and immediate / investigation / hardening steps.

![Prioritized remediation](docs/screenshots/incident_remediation.png)

A sample PDF report generated from the bundled sample data is included at
[`docs/sample_incident_report.pdf`](docs/sample_incident_report.pdf).

---

## How it works (architecture)

```
raw logs ─▶ ingestion ─▶ normalization ─▶ DuckDB ─▶ feature windows
                                                        │
                                                        ▼
                                          Isolation Forest (ONNX Runtime)
                                                        │  anomalies
                                                        ▼
                                                    HDBSCAN
                                                        │  attack-pattern clusters
                                                        ▼
                              ┌───────────────────────────────────────────┐
                              │            Hybrid analysis                 │
                              │  deterministic IOCs / attack-type / MITRE  │
                              │      +  local LLM (Ollama) narration       │
                              └───────────────────────────────────────────┘
                                                        │  structured incident
                                                        ▼
                                            PDF report  +  Streamlit UI
```

**The hybrid analysis in detail**

- **Deterministic layer** (`llm_integration/indicators.py`): queries the cluster's
  exact `(host, hour)` windows and computes IOCs (top source IPs, targeted users,
  ports, time window, event counts, notable lines), classifies the attack type
  (brute force, credential stuffing, port scan, privilege escalation, C2 beacon,
  web-app attack, data exfiltration, or unknown), derives a MITRE ATT&CK baseline,
  and produces value-filled remediation seeds. It never raises on odd/missing
  data.
- **LLM layer** (`llm_integration/schemas.py` + `client.py`): the deterministic
  facts are injected into a compact prompt, and the JSON schema of
  `IncidentReportSchema` is passed to Ollama as a `format` constraint so the model
  is grammatically forced to emit conforming JSON. Validators are lenient about
  small-model quirks (capitalization, percentages, stray list items) so cosmetic
  issues degrade gracefully.
- **Grounding & fallback** (`llm_integration/enrichment.py`): the two layers are
  merged. The deterministic baseline backfills any field the model left weak, and
  ungrounded LLM text is discarded in favor of fact-derived content. The merged
  result is persisted so it survives reloads.

---

## Project structure

```
src/security_analyzer/
  main.py             FastAPI entry point (startup DB init, device detection)
  config.py           Settings (Pydantic; SA_-prefixed env vars / .env)
  database.py         DuckDB connection + schema
  models/             Core domain models (RawLog, ParsedLog, Anomaly, Cluster, Incident)
  schemas/            API request/response models
  ingestion/          scanner (file discovery + type classification), parsers, pipeline
  normalization/      parsed-record -> standardized schema
  ml_pipeline/        feature engineering, Isolation Forest training + ONNX inference,
                      HDBSCAN clustering
  llm_integration/    indicators (deterministic IOC/attack-type/MITRE), structured
                      LLM schema, Ollama client, enrichment (hybrid merge + grounding)
  reporting/          PDF incident report rendering (ReportLab)
  api/v1/routes/      ingest, logs, predict, incidents/cluster/analyze,
                      export-report, ollama (model listing) routers
  utils/              logging + hardware detection
ui/                   Streamlit dashboard (app.py, requirements.txt, Dockerfile,
                      .streamlit/ theme)
data/                 sample logs (attack-representative)
models/               trained ML artifacts (generated)
reports/              generated PDF reports (generated)
tests/                unit + integration tests
Dockerfile            API container image
docker-compose.yml    API + Streamlit UI + Ollama stack
pyproject.toml        package metadata, dependencies, build backend
```

---

## Requirements

- **Python 3.11+**
- [Poetry](https://python-poetry.org/) (recommended) or plain `pip`
- [Ollama](https://ollama.com/) with at least one model pulled (for LLM analysis)
- Optional: an NVIDIA/AMD/Intel GPU for faster inference (see
  [CPU / GPU selection](#cpu--gpu-selection))
- Optional but easiest: **Docker** + Docker Compose

---

## Installation

You can run everything with Docker, or set up a local development environment.

### Option A — Docker (recommended)

The compose stack runs the API, the Streamlit UI, and an Ollama service together:

```bash
docker compose up --build
#   API    -> http://localhost:8000   (interactive docs at /docs)
#   UI     -> http://localhost:8501
#   Ollama -> http://localhost:11434
```

The first time, pull a model into the bundled Ollama service so analysis works:

```bash
docker compose exec ollama ollama pull llama3.2:1b
```

The DuckDB database and pulled models persist in named volumes. Drop raw logs into
`./data` on the host (mounted into the API container) to ingest them.

### Option B — Local development

Install the package and its dependencies:

```bash
poetry install
# or, with pip:
pip install .
```

GPU acceleration is optional. By default the CPU ONNX Runtime is installed so
hardware detection works out of the box:

```bash
# NVIDIA / CUDA (Linux or Windows)
poetry install -E gpu        # or:  pip install .[gpu]

# Windows DirectML (most DX12 GPUs)
poetry install -E directml   # or:  pip install .[directml]
```

> Running from a bare source checkout without installing the package? Set
> `PYTHONPATH=src` so `security_analyzer` is importable, e.g.
> `PYTHONPATH=src uvicorn security_analyzer.main:app`. `poetry install` /
> `pip install .` make this unnecessary, and `pytest` sets it automatically.

Install [Ollama](https://ollama.com/download) and pull a model (one-time):

```bash
# winget install Ollama.Ollama   # (Windows)  — or download from the site
ollama pull llama3.2:1b          # ~1.3 GB; small & CPU-friendly
# Ollama serves on http://127.0.0.1:11434 by default.
```

Run the backend:

```bash
poetry run security-analyzer
# or
poetry run uvicorn security_analyzer.main:app --reload
```

Run the Streamlit UI (its deps are pinned separately in `ui/requirements.txt`):

```bash
pip install -r ui/requirements.txt
streamlit run ui/app.py
# UI on http://127.0.0.1:8501, talks to the API at http://127.0.0.1:8000 by default.
# Point it elsewhere with the API_BASE_URL environment variable.
```

---

## Usage guide

### Using the web UI

The dashboard (sidebar navigation) is the easiest way to drive the whole pipeline:

1. **Overview** — confirm the backend is online and whether it resolved to CPU or
   GPU. Pick the **Ollama model** to use for analysis from the sidebar selector.
2. **Ingest** — scan a directory of logs into DuckDB (leave the field blank to use
   the server's configured directory, which defaults to the bundled `data/`).
3. **Logs** — browse the normalized records.
4. **Incidents** — click **Run clustering** to detect anomalies and group them.
   Expand a cluster to see its details, then **Analyze with local LLM** to generate
   the report (a progress bar shows an estimated duration). The incident view
   renders the severity, MITRE techniques, an IOC panel, a visual attack path, and
   prioritized remediation. Use **Generate PDF report** to export it.

### End-to-end via the API

The same flow over HTTP (offline; the analyze step needs Ollama running):

```bash
# 1. Ingest the bundled samples (or pass {"directory": "/path/to/logs"}).
curl -X POST http://127.0.0.1:8000/api/v1/ingest \
  -H 'Content-Type: application/json' -d '{}'

# 2. Train the anomaly model (trains on what's ingested; bootstraps if empty).
python -m security_analyzer.ml_pipeline.train

# 3. Cluster anomalies into attack patterns.
curl -X POST http://127.0.0.1:8000/api/v1/cluster

# 4. List incidents (each includes deterministic indicators + any saved analysis).
curl http://127.0.0.1:8000/api/v1/incidents

# 5. Analyze a cluster by its label (optionally choose a model).
curl -X POST http://127.0.0.1:8000/api/v1/incidents/1/analyze \
  -H 'Content-Type: application/json' -d '{"model": "llama3.2:1b"}'

# 6. Export a PDF for an analyzed cluster.
curl -L http://127.0.0.1:8000/api/v1/export-report/1 -o incident.pdf
```

### Selected API endpoints

| Method & path | Purpose |
| --- | --- |
| `GET /health` | Liveness + resolved compute device. |
| `POST /api/v1/ingest` | Scan & normalize a log directory into DuckDB. |
| `GET /api/v1/logs` | Query normalized logs (`limit`, `offset`). |
| `POST /api/v1/predict-anomaly` | Score a single feature vector. |
| `GET /api/v1/predict-anomaly/features` | List the model's feature columns. |
| `POST /api/v1/cluster` | Run anomaly detection + HDBSCAN clustering. |
| `GET /api/v1/incidents` | Clusters with indicators (and persisted analysis). |
| `POST /api/v1/incidents/{label}/analyze` | Generate & persist the hybrid report (optional `{"model": ...}`). |
| `GET /api/v1/export-report/{label}` | Download the incident PDF. |
| `GET /api/v1/ollama/models` | List locally available Ollama models. |

Interactive API docs are available at `http://127.0.0.1:8000/docs`.

### Anomaly scoring directly

`POST /api/v1/predict-anomaly` accepts either an ordered list (matching the feature
columns) or a mapping keyed by feature name (missing names default to `0`):

```bash
# Ordered: [total_events, failed_auth_count, success_auth_count,
#           distinct_source_ips, error_count, warning_count]
curl -X POST http://127.0.0.1:8000/api/v1/predict-anomaly \
  -H 'Content-Type: application/json' \
  -d '{"features": [500, 480, 1, 300, 200, 50]}'

# or keyed by name
curl -X POST http://127.0.0.1:8000/api/v1/predict-anomaly \
  -H 'Content-Type: application/json' \
  -d '{"features": {"failed_auth_count": 480, "distinct_source_ips": 300}}'
```

The `anomaly_score` is normalized to `[0, 1]` (higher = more anomalous; `0.5` is
the decision boundary). If the model hasn't been trained, the endpoint returns
`503` with guidance rather than crashing.

---

## Choosing an LLM model

The analysis model is fully your choice — pick any model you've pulled into Ollama
from the UI sidebar, the `SA_OLLAMA_MODEL` setting, or the `model` field on the
`analyze` endpoint. Recommendations:

| Environment | Suggested models | Notes |
| --- | --- | --- |
| **CPU / laptop** | `llama3.2:1b`, `llama3.2:3b` | Fast and light; the deterministic grounding keeps reports specific despite the small model. |
| **GPU workstation** | `qwen3:14b`, `mistral-small3.1:24b` | Noticeably richer narration and attack-chain reasoning. |

Because the deterministic layer always supplies IOCs, attack-type, MITRE baseline,
and remediation seeds, even the 1B model yields a concrete, actionable report —
larger models mainly improve the prose and chain reconstruction.

### CPU / GPU selection

`SA_DEVICE=auto` (the default) resolves to a GPU execution path when ONNX Runtime
reports a GPU provider (CUDA / DirectML / ROCm / TensorRT / MIGraphX), otherwise
CPU. Force a device with `SA_DEVICE=cpu` or `SA_DEVICE=gpu`. The resolved device is
reported by `/health`, shown in the UI, and logged at startup. To enable GPU,
install the matching ONNX Runtime extra (see [Installation](#option-b--local-development)).

---

## Configuration

Settings are read from environment variables (prefix `SA_`) or a `.env` file:

| Setting | Env var | Default | Description |
| --- | --- | --- | --- |
| `database_path` | `SA_DATABASE_PATH` | `./security_analyzer.duckdb` | DuckDB file location. |
| `log_dir` | `SA_LOG_DIR` | `./data` | Default directory to ingest. |
| `reports_dir` | `SA_REPORTS_DIR` | `./reports` | Where generated PDF reports are saved. |
| `models_dir` | `SA_MODELS_DIR` | `./models` | Where trained ML artifacts are stored. |
| `device` | `SA_DEVICE` | `auto` | Compute device: `auto`, `cpu`, `gpu`. |
| `ollama_model` | `SA_OLLAMA_MODEL` | `llama3.2:1b` | Default Ollama model for analysis. |
| `ollama_host` | `SA_OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama server URL. |

The Streamlit UI additionally reads `API_BASE_URL` (default
`http://127.0.0.1:8000`) to locate the backend.

---

## Recommended use cases

- **Incident triage on isolated/air-gapped networks.** Because nothing leaves the
  host, it suits classified, OT/ICS, or otherwise network-restricted environments
  where cloud SOC tooling is not permitted.
- **Homelab / small-team security monitoring.** Point it at SSH/auth logs, web
  server logs, and app logs to surface brute-force, scanning, privilege-escalation,
  and web-attack patterns without standing up a full SIEM.
- **Post-incident / forensic log review.** Drop an exported batch of logs into
  `data/`, run the pipeline, and get clustered attack patterns with IOCs, a MITRE
  mapping, and a shareable PDF.
- **A grounding/enrichment layer in front of a SIEM.** Use the deterministic IOCs
  and attack-type classification as structured signal, and the LLM report as an
  analyst-ready narrative, while your SIEM owns alerting and rule-based severity.
- **Privacy-preserving demos & training.** A self-contained, reproducible way to
  show anomaly detection → clustering → LLM incident analysis end-to-end on a
  laptop. The bundled `data/` samples include representative attack scenarios.

**Scope & limitations.** This is an analysis copilot, not a real-time IDS/SIEM: it
runs as a batch pipeline over ingested logs rather than streaming. LLM output is
assistive and should be reviewed by an analyst. Detection quality depends on the
volume and variety of ingested logs (the anomaly model needs enough windows to
learn a baseline).

---

## Testing

The suite combines unit and integration tests. `pytest` adds `src/` to the path
automatically (via `pyproject.toml`), so no extra setup is needed:

```bash
poetry run pytest
# or, in an activated environment:
pytest
```
