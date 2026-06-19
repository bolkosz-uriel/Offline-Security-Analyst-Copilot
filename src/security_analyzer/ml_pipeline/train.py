"""Train an Isolation Forest and export it to ONNX (Milestone 2).

Pipeline:
1. Engineer features from ``parsed_logs`` (auto-ingesting the bundled ``data/``
   directory if the store is empty so there is always something to train on).
2. Fit a scikit-learn :class:`~sklearn.ensemble.IsolationForest`.
3. Convert the fitted model to ONNX with ``skl2onnx``.
4. Persist the model and a small JSON sidecar of feature column names so
   inference stays in lockstep with training.

Runnable as ``python -m security_analyzer.ml_pipeline.train``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from skl2onnx import convert_sklearn, get_latest_tested_opset_version
from skl2onnx.common.data_types import FloatTensorType
from sklearn.ensemble import IsolationForest

from security_analyzer.config import Settings, get_settings
from security_analyzer.ml_pipeline.features import FEATURE_COLUMNS, build_feature_table
from security_analyzer.utils.logging_config import get_logger

logger = get_logger(__name__)

MODEL_FILENAME = "isolation_forest.onnx"
METADATA_FILENAME = "isolation_forest.meta.json"


@dataclass
class TrainResult:
    """Summary of a training run."""

    model_path: Path
    metadata_path: Path
    n_samples: int
    n_features: int
    feature_columns: list[str]

    def as_dict(self) -> dict[str, object]:
        return {
            "model_path": str(self.model_path),
            "metadata_path": str(self.metadata_path),
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "feature_columns": self.feature_columns,
        }


def model_paths(settings: Settings | None = None) -> tuple[Path, Path]:
    """Return the ``(model_path, metadata_path)`` for the configured models dir."""

    settings = settings or get_settings()
    models_dir = settings.models_dir
    return models_dir / MODEL_FILENAME, models_dir / METADATA_FILENAME


def train(
    settings: Settings | None = None,
    *,
    auto_ingest: bool = True,
    n_estimators: int = 100,
    contamination: float | str = "auto",
    random_state: int = 42,
) -> TrainResult:
    """Train the Isolation Forest and export it to ONNX.

    When ``auto_ingest`` is true and the store has no usable features, the bundled
    ``settings.log_dir`` directory is ingested first so training always has input.
    """

    settings = settings or get_settings()

    table = build_feature_table(settings)
    if table.is_empty and auto_ingest:
        # Lazy import keeps the ingestion graph out of the inference path.
        from security_analyzer.ingestion.pipeline import ingest_directory

        logger.info(
            "No features found; ingesting bundled data from %s before training.",
            settings.log_dir,
        )
        ingest_directory(settings.log_dir, settings=settings)
        table = build_feature_table(settings)

    if table.is_empty:
        raise RuntimeError(
            "No training data available. Ingest logs first "
            "(POST /api/v1/ingest or run ingest_directory)."
        )

    matrix = table.matrix.astype(np.float32)
    n_samples, n_features = matrix.shape
    logger.info(
        "Training IsolationForest on %d sample(s) x %d feature(s).",
        n_samples,
        n_features,
    )

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
    )
    model.fit(matrix)

    initial_types = [("input", FloatTensorType([None, n_features]))]
    # Pin both opsets explicitly: cap the ai.onnx.ml domain at v3 (newer ``onnx``
    # packages advertise v4, which the installed skl2onnx cannot yet emit) while
    # using skl2onnx's latest tested opset for the default ONNX domain.
    target_opset = {"": get_latest_tested_opset_version(), "ai.onnx.ml": 3}
    onnx_model = convert_sklearn(
        model,
        initial_types=initial_types,
        target_opset=target_opset,
    )

    model_path, metadata_path = model_paths(settings)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(onnx_model.SerializeToString())

    metadata = {
        "feature_columns": table.columns,
        "n_features": n_features,
        "n_samples": n_samples,
        "model_type": "IsolationForest",
        "n_estimators": n_estimators,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    logger.info("Saved ONNX model to %s", model_path)
    logger.info("Saved metadata to %s", metadata_path)

    return TrainResult(
        model_path=model_path,
        metadata_path=metadata_path,
        n_samples=n_samples,
        n_features=n_features,
        feature_columns=table.columns,
    )


def main() -> None:
    """CLI entry point: train and print a short JSON summary."""

    result = train()
    print(json.dumps(result.as_dict(), indent=2))
    print(f"\nFeature columns: {', '.join(FEATURE_COLUMNS)}")


if __name__ == "__main__":
    main()
