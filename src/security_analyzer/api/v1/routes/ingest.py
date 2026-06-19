"""Ingestion endpoint: scan a directory and load logs into DuckDB."""

from __future__ import annotations

from fastapi import APIRouter

from security_analyzer.ingestion.pipeline import ingest_directory
from security_analyzer.schemas import IngestRequest, IngestResponse

router = APIRouter(tags=["ingestion"])


@router.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest) -> IngestResponse:
    """Run the ingestion pipeline over the requested directory."""

    result = ingest_directory(request.directory)
    return IngestResponse(**result.as_dict())
