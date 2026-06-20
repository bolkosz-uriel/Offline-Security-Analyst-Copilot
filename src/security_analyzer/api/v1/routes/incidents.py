"""Incidents & clustering endpoints (Milestone 3).

``GET /incidents`` surfaces anomalous log windows grouped into attack patterns by
HDBSCAN. ``POST /cluster`` (re)runs the end-to-end flow: build feature windows,
score them with the Isolation Forest, persist anomalies, cluster them, and store
the resulting groups. Milestone 5 will layer LLM enrichment on top of these.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from security_analyzer.ml_pipeline.clustering import fetch_incidents, run_clustering
from security_analyzer.ml_pipeline.detector import ModelNotFoundError

router = APIRouter(tags=["incidents"])


@router.get("/incidents")
def list_incidents() -> list[dict]:
    """Return clustered anomalies grouped by attack pattern.

    Each incident reports its ``cluster_label`` (``-1`` == noise/outliers), a
    generated ``description``, the member ``count``, and the member anomalies
    (with host/timestamp context).
    """

    return fetch_incidents()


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
