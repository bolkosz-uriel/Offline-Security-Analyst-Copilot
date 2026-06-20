"""API request/response schemas (distinct from internal core models)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response for the health check, including resolved compute device."""

    status: str = "ok"
    app_name: str
    version: str
    device: dict[str, Any]


class IngestRequest(BaseModel):
    """Request to ingest logs from a directory."""

    directory: Optional[str] = Field(
        default=None,
        description="Directory to scan. Defaults to the configured log_dir.",
    )


class IngestResponse(BaseModel):
    """Summary returned after an ingestion run."""

    files_scanned: int
    records_ingested: int
    by_type: dict[str, int]


class AnalyzeIncidentRequest(BaseModel):
    """Optional overrides for an analyze run."""

    model: Optional[str] = Field(
        default=None,
        description=(
            "Ollama model tag to use (e.g. 'llama3.2:1b'). Defaults to the "
            "server's configured model when omitted."
        ),
    )


class OllamaModelsResponse(BaseModel):
    """Locally available Ollama models plus the configured default."""

    models: list[str] = Field(default_factory=list)
    default: str
    available: bool = True


class ParsedLogResponse(BaseModel):
    """A normalized log row served from DuckDB."""

    id: int
    raw_log_id: int
    timestamp: Optional[datetime] = None
    hostname: Optional[str] = None
    facility: Optional[str] = None
    severity: Optional[str] = None
    message_body: dict[str, Any] = Field(default_factory=dict)
