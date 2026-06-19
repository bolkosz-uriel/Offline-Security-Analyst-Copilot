"""Anomaly prediction endpoint (Milestone 2).

Exposes ``POST /predict-anomaly`` which scores a single feature vector with the
ONNX Isolation Forest model and reports the resolved compute device.
"""

from __future__ import annotations

from typing import Union

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from security_analyzer.ml_pipeline.detector import (
    IsolationForestDetector,
    ModelNotFoundError,
)
from security_analyzer.ml_pipeline.features import FEATURE_COLUMNS

router = APIRouter(tags=["anomaly"])

# Cached detector so the ONNX session is created once and reused across requests.
_detector: IsolationForestDetector | None = None


def _get_detector() -> IsolationForestDetector:
    """Return a loaded detector, (re)loading lazily until the model exists."""

    global _detector
    if _detector is None or not _detector.is_loaded:
        detector = IsolationForestDetector()
        detector.load()  # raises ModelNotFoundError if not trained yet
        _detector = detector
    return _detector


class PredictRequest(BaseModel):
    """Feature vector to score.

    ``features`` may be an ordered list of floats (matching ``FEATURE_COLUMNS``)
    or a mapping of feature name -> value (missing names default to 0).
    """

    features: Union[list[float], dict[str, float]] = Field(
        ...,
        description="Feature vector as an ordered list or a name->value mapping.",
        examples=[[12, 8, 1, 5, 3, 2], {"failed_auth_count": 40, "distinct_source_ips": 30}],
    )


class PredictResponse(BaseModel):
    """Anomaly score, decision, and the device used for inference."""

    anomaly_score: float = Field(..., description="Normalized score in [0,1]; higher == more anomalous.")
    is_anomaly: bool
    device: str


@router.get("/predict-anomaly/features")
def list_features() -> dict[str, list[str]]:
    """Return the ordered feature names the model expects."""

    return {"feature_columns": list(FEATURE_COLUMNS)}


@router.post("/predict-anomaly", response_model=PredictResponse)
def predict_anomaly(request: PredictRequest) -> PredictResponse:
    """Score a feature vector for anomalousness."""

    try:
        detector = _get_detector()
    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Anomaly model is not trained yet. Run "
                "`python -m security_analyzer.ml_pipeline.train` to create it."
            ),
        ) from exc

    try:
        result = detector.predict(request.features)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    return PredictResponse(**result)
