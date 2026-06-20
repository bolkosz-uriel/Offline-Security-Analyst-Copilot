"""PDF report export endpoint (Milestone 5).

``GET /api/v1/export-report/{cluster_label}`` fetches a previously LLM-enriched
incident and streams back a generated PDF. Cluster label is the consistent
user-facing key used throughout the incidents API (it is what ``GET /incidents``
exposes and what ``POST /incidents/{cluster_label}/analyze`` consumes).
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

from security_analyzer.config import get_settings
from security_analyzer.reporting import (
    IncidentNotAnalyzedError,
    fetch_enriched_incident,
    render_incident_report,
)
from security_analyzer.utils.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["reports"])


@router.get("/export-report/{cluster_label}")
def export_report(cluster_label: int) -> FileResponse:
    """Generate and download a PDF report for an analyzed incident.

    Error handling (never crashes):
    - ``404`` if the cluster has not been analyzed yet (run ``/analyze`` first).
    - ``500`` only for genuinely unexpected rendering failures (logged).
    """

    settings = get_settings()
    try:
        incident = fetch_enriched_incident(settings, cluster_label)
    except IncidentNotAnalyzedError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc

    try:
        pdf_path = render_incident_report(incident, settings)
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("Failed to render PDF for cluster %s", cluster_label)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate PDF report: {exc}",
        ) from exc

    logger.info("Serving PDF report %s", pdf_path)
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=pdf_path.name,
    )
