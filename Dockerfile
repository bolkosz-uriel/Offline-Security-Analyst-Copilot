# Offline Security Analyst Copilot - API image
# Lean CPU-only image. GPU runtimes are intentionally NOT installed by default.
FROM python:3.12-slim

# Keep Python output unbuffered and avoid writing .pyc files.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Copy only the metadata + sources needed for the build first so the install
# layer can be cached when only unrelated files change. README.md is required
# because pyproject.toml references it as the project readme.
COPY pyproject.toml README.md ./
COPY src ./src

# Install the project (poetry-core build backend handles the src/ layout).
RUN pip install .

# DuckDB file and ingested logs live under /app/data by default (see compose).
RUN mkdir -p /app/data /app/db
ENV SA_DATABASE_PATH=/app/data/security_analyzer.duckdb \
    SA_LOG_DIR=/app/data

EXPOSE 8000

# Bind to 0.0.0.0 so the API is reachable from outside the container.
CMD ["uvicorn", "security_analyzer.main:app", "--host", "0.0.0.0", "--port", "8000"]
