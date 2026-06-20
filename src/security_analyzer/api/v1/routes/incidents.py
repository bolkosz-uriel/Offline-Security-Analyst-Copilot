"""Incidents, clustering & LLM enrichment endpoints (Milestones 3-4).

``GET /incidents`` surfaces anomalous log windows grouped into attack patterns by
HDBSCAN. ``POST /cluster`` (re)runs the end-to-end flow: build feature windows,
score them with the Isolation Forest, persist anomalies, cluster them, and store
the resulting groups. ``POST /incidents/{cluster_label}/analyze`` (Milestone 4)
enriches a cluster with a structured, LLM-generated incident report via Ollama.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from security_analyzer.llm_integration import (
    IncidentNotFoundError,
    OllamaResponseError,
    OllamaUnavailableError,
    analyze_incident,
    fetch_persisted_analyses,
)
from security_analyzer.ml_pipeline.clustering import fetch_incidents, run_clustering
from security_analyzer.schemas.api import AnalyzeIncidentRequest
from security_analyzer.ml_pipeline.detector import ModelNotFoundError
from security_analyzer.utils.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["incidents"])


@router.get("/incidents")
def list_incidents() -> list[dict]:
    """Return clustered anomalies grouped by attack pattern.

    Each incident reports its ``cluster_label`` (``-1`` == noise/outliers), a
    generated ``description``, the member ``count``, and the member anomalies
    (with host/timestamp context). Any previously persisted hybrid analysis is
    re-attached under ``analysis`` so a UI reload keeps full context.
    """

    incidents = fetch_incidents()
    analyses = fetch_persisted_analyses()
    for incident in incidents:
        persisted = analyses.get(int(incident["cluster_label"]))
        if persisted:
            incident["analysis"] = persisted
    return incidents


@router.post("/cluster")
def trigger_clustering(min_cluster_size: int = 2) -> dict:
    """Run anomaly detection + HDBSCAN clustering over the ingested logs.

    Returns a summary of the run. Responds ``503`` when the anomaly model has
    not been trained yet rather than crashing.
    """

    try:
        result = run_clustering(min_cluster_size=min_cluster_size)
    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Anomaly model is not trained yet. Run "
                "`python -m security_analyzer.ml_pipeline.train` to create it."
            ),
        ) from exc

    return result.as_dict()


@router.post("/incidents/{cluster_label}/analyze")
def analyze_cluster(
    cluster_label: int, request: AnalyzeIncidentRequest | None = None
) -> dict:
    """Enrich a cluster with a structured, LLM-generated incident report.

    Gathers the cluster's log evidence, asks the local Ollama model for a
    schema-constrained analysis, persists it to the ``incidents`` table, and
    returns the stored report.

    Error handling (never crashes):
    - ``404`` if no cluster matches ``cluster_label`` (run clustering first).
    - ``503`` if Ollama is unreachable, with guidance to start it / pull a model.
    - ``502`` if the model returns a response that fails schema validation.
    """

    model = request.model if request else None
    try:
        return analyze_incident(cluster_label, model=model)
    except IncidentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except OllamaUnavailableError as exc:
        logger.warning("Ollama unavailable for cluster %s: %s", cluster_label, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Local LLM (Ollama) is unavailable. Install and start Ollama, then "
                "pull a small model, e.g. `ollama pull llama3.2:1b`. "
                f"Underlying error: {exc}"
            ),
        ) from exc
    except OllamaResponseError as exc:
        logger.warning("Ollama bad response for cluster %s: %s", cluster_label, exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM returned an invalid incident report: {exc}",
        ) from exc
