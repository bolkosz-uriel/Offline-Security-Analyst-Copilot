"""ONNX-backed Isolation Forest anomaly detector (Milestone 2).

Loads the ONNX model exported by :mod:`security_analyzer.ml_pipeline.train` and
runs inference through ONNX Runtime, using the execution providers resolved from
the configured/detected device (GPU-first with CPU fallback).

The raw Isolation Forest score (decision-function style: higher == more normal)
is normalized to ``[0, 1]`` where **higher == more anomalous**, which is the
contract the API and downstream milestones rely on.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from security_analyzer.config import Settings, get_settings
from security_analyzer.ml_pipeline.features import FEATURE_COLUMNS, vector_from_mapping
from security_analyzer.ml_pipeline.train import model_paths
from security_analyzer.utils.hardware import DeviceInfo, detect_device
from security_analyzer.utils.logging_config import get_logger

logger = get_logger(__name__)

# Default decision threshold on the normalized [0, 1] score. 0.5 corresponds to
# the Isolation Forest's own decision boundary (decision_function == 0).
DEFAULT_THRESHOLD = 0.5


def resolve_onnx_providers(device: DeviceInfo | None = None) -> list[str]:
    """Return the ONNX Runtime provider list to use for inference."""

    device = device or detect_device()
    return device.onnx_providers


class ModelNotFoundError(FileNotFoundError):
    """Raised when the ONNX model file is missing (i.e. training has not run)."""


class IsolationForestDetector:
    """ONNX-backed Isolation Forest detector.

    Parameters
    ----------
    settings:
        Application settings (locates the model under ``models_dir``).
    device:
        Resolved device; defaults to auto-detection. Providers come from
        ``device.onnx_providers`` so GPU is used when available, else CPU.
    threshold:
        Normalized-score threshold above which a sample is flagged anomalous.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        device: DeviceInfo | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self.settings = settings or get_settings()
        self.device = device or detect_device(self.settings)
        self.providers = resolve_onnx_providers(self.device)
        self.threshold = threshold

        self.model_path, self.metadata_path = model_paths(self.settings)
        self.feature_columns: list[str] = list(FEATURE_COLUMNS)
        self._session = None
        self._input_name: str | None = None
        self._score_output_name: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def load(self) -> "IsolationForestDetector":
        """Load the ONNX model and create the inference session (idempotent)."""

        if self._session is not None:
            return self

        if not self.model_path.exists():
            raise ModelNotFoundError(
                f"ONNX model not found at {self.model_path}. "
                "Train it first: python -m security_analyzer.ml_pipeline.train"
            )

        if self.metadata_path.exists():
            try:
                meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                cols = meta.get("feature_columns")
                if isinstance(cols, list) and cols:
                    self.feature_columns = [str(c) for c in cols]
            except (json.JSONDecodeError, OSError):  # pragma: no cover - defensive
                logger.warning("Could not read model metadata; using default columns.")

        import onnxruntime as ort

        try:
            session = ort.InferenceSession(
                str(self.model_path), providers=self.providers
            )
        except Exception:  # pragma: no cover - provider fallback safety net
            logger.warning(
                "Failed to init session with providers %s; falling back to CPU.",
                self.providers,
            )
            session = ort.InferenceSession(
                str(self.model_path), providers=["CPUExecutionProvider"]
            )

        self._session = session
        self._input_name = session.get_inputs()[0].name
        self._score_output_name = self._select_score_output(session)
        logger.info(
            "Loaded ONNX model %s (providers=%s, score_output=%s).",
            self.model_path.name,
            session.get_providers(),
            self._score_output_name,
        )
        return self

    @staticmethod
    def _select_score_output(session) -> str:
        """Pick the float "score" output among skl2onnx's outputs.

        skl2onnx emits a ``label`` (int) and a ``scores`` (float) output for
        IsolationForest, but names/order can vary, so be defensive.
        """

        outputs = session.get_outputs()
        # Prefer an output whose name mentions "score".
        for out in outputs:
            if "score" in out.name.lower():
                return out.name
        # Otherwise prefer a non-label, float-typed output.
        for out in outputs:
            if "label" not in out.name.lower():
                return out.name
        # Last resort: the final output.
        return outputs[-1].name

    @staticmethod
    def _normalize(raw_score: float) -> float:
        """Map a decision-function score to ``[0, 1]`` (higher == more anomalous).

        Isolation Forest's decision function is higher for normal points and
        negative for anomalies; ``sigmoid(-score)`` inverts and squashes it so
        anomalies approach 1 and the boundary (score 0) maps to 0.5.
        """

        try:
            return 1.0 / (1.0 + math.exp(raw_score))
        except OverflowError:  # pragma: no cover - extreme scores
            return 0.0 if raw_score > 0 else 1.0

    def _raw_scores(self, matrix: np.ndarray) -> np.ndarray:
        """Run the session and return raw decision-function scores, shape (n,)."""

        assert self._session is not None and self._input_name is not None
        result = self._session.run(
            [self._score_output_name], {self._input_name: matrix.astype(np.float32)}
        )[0]
        arr = np.asarray(result, dtype=np.float64).reshape(-1)
        return arr

    def predict(
        self, features: np.ndarray | list[float] | dict[str, float]
    ) -> dict[str, object]:
        """Predict the anomaly score for a single feature vector.

        Accepts a numpy array/list of floats (ordered as ``feature_columns``) or
        a mapping of feature name -> value. Returns ``anomaly_score`` in
        ``[0, 1]`` (higher == more anomalous), ``is_anomaly`` and ``device``.
        """

        self.load()
        matrix = self._as_matrix(features)
        raw = self._raw_scores(matrix)
        score = self._normalize(float(raw[0]))
        return {
            "anomaly_score": score,
            "is_anomaly": bool(score >= self.threshold),
            "device": self.device.resolved,
        }

    def predict_batch(
        self, matrix: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict for many feature vectors at once.

        Returns ``(scores, is_anomaly)`` numpy arrays of shape ``(n,)``.
        """

        self.load()
        matrix = np.asarray(matrix, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        raw = self._raw_scores(matrix)
        scores = np.array([self._normalize(float(v)) for v in raw], dtype=np.float64)
        flags = scores >= self.threshold
        return scores, flags

    def _as_matrix(
        self, features: np.ndarray | list[float] | dict[str, float]
    ) -> np.ndarray:
        """Coerce supported input shapes into a ``(1, n_features)`` float matrix."""

        if isinstance(features, dict):
            return vector_from_mapping(features)

        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        expected = len(self.feature_columns)
        if arr.shape[1] != expected:
            raise ValueError(
                f"Expected {expected} features {self.feature_columns}, "
                f"got {arr.shape[1]}."
            )
        return arr
