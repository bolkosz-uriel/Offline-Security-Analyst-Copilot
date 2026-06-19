"""Tests for the Milestone 2 anomaly-detection pipeline.

Covers DuckDB feature engineering on a temp database and an end-to-end
train -> ONNX export -> load -> predict smoke test, plus the API endpoint.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from security_analyzer.config import Settings
from security_analyzer.ingestion.pipeline import ingest_directory
from security_analyzer.ml_pipeline.detector import (
    IsolationForestDetector,
    ModelNotFoundError,
)
from security_analyzer.ml_pipeline.features import FEATURE_COLUMNS, build_feature_table
from security_analyzer.ml_pipeline.train import train

AUTH_LOG = (
    "Jun 18 09:01:12 web01 sshd[4410]: Accepted password for alice from 192.168.1.20 port 53122 ssh2\n"
    "Jun 18 09:02:33 web01 sshd[4412]: Failed password for bob from 203.0.113.7 port 51044 ssh2\n"
    "Jun 18 09:02:35 web01 sshd[4412]: Failed password for invalid user admin from 203.0.113.7 port 51046 ssh2\n"
)

APP_JSONL = (
    '{"timestamp": "2026-06-18T09:10:00Z", "level": "INFO", "hostname": "api01", "message": "ok"}\n'
    '{"timestamp": "2026-06-18T09:10:05Z", "level": "WARNING", "hostname": "api01", "message": "slow"}\n'
    '{"timestamp": "2026-06-18T09:10:09Z", "level": "ERROR", "hostname": "api01", "message": "boom"}\n'
)


def _make_settings(tmp_path: Path, *, with_data: bool = True) -> Settings:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    if with_data:
        (data_dir / "auth.log").write_text(AUTH_LOG, encoding="utf-8")
        (data_dir / "app.jsonl").write_text(APP_JSONL, encoding="utf-8")
    return Settings(
        database_path=tmp_path / "test.duckdb",
        log_dir=data_dir,
        models_dir=tmp_path / "models",
    )


def _row_for(frame, hostname: str) -> dict:
    for row in frame.iter_rows(named=True):
        if row["hostname"] == hostname:
            return row
    raise AssertionError(f"No feature row for hostname {hostname!r}")


def test_build_feature_table_empty(tmp_path):
    settings = _make_settings(tmp_path, with_data=False)

    table = build_feature_table(settings)

    assert table.is_empty
    assert table.columns == FEATURE_COLUMNS
    assert table.matrix.shape == (0, len(FEATURE_COLUMNS))


def test_build_feature_table_aggregations(tmp_path):
    settings = _make_settings(tmp_path)
    ingest_directory(settings.log_dir, settings=settings)

    table = build_feature_table(settings)

    assert not table.is_empty
    assert table.columns == FEATURE_COLUMNS
    assert table.matrix.shape[1] == len(FEATURE_COLUMNS)

    web = _row_for(table.frame, "web01")
    assert web["total_events"] == 3
    assert web["failed_auth_count"] == 2
    assert web["success_auth_count"] == 1
    assert web["distinct_source_ips"] == 2
    assert web["error_count"] == 0
    assert web["warning_count"] == 0

    api = _row_for(table.frame, "api01")
    assert api["total_events"] == 3
    assert api["error_count"] == 1
    assert api["warning_count"] == 1
    assert api["failed_auth_count"] == 0


def test_train_exports_onnx_and_metadata(tmp_path):
    settings = _make_settings(tmp_path)

    result = train(settings)

    assert result.model_path.exists()
    assert result.metadata_path.exists()
    assert result.n_features == len(FEATURE_COLUMNS)
    assert result.feature_columns == FEATURE_COLUMNS


def test_train_auto_ingests_when_empty(tmp_path):
    # No pre-ingestion: train() should ingest the bundled log_dir itself.
    settings = _make_settings(tmp_path)

    result = train(settings)

    assert result.n_samples > 0
    assert result.model_path.exists()


def test_end_to_end_train_load_predict(tmp_path):
    settings = _make_settings(tmp_path)
    train(settings)

    detector = IsolationForestDetector(settings=settings).load()

    # List input (ordered like FEATURE_COLUMNS).
    normal = detector.predict([3, 1, 1, 1, 0, 0])
    assert set(normal) == {"anomaly_score", "is_anomaly", "device"}
    assert 0.0 <= normal["anomaly_score"] <= 1.0
    assert isinstance(normal["is_anomaly"], bool)

    # Mapping input with missing features defaulting to 0.
    mapped = detector.predict({"failed_auth_count": 5, "total_events": 9})
    assert 0.0 <= mapped["anomaly_score"] <= 1.0

    # An extreme attack-like window should score higher than a quiet one.
    quiet, _ = detector.predict_batch(np.array([[2, 0, 1, 1, 0, 0]], dtype=np.float32))
    loud, _ = detector.predict_batch(
        np.array([[500, 480, 1, 300, 200, 50]], dtype=np.float32)
    )
    assert loud[0] >= quiet[0]


def test_detector_missing_model_raises(tmp_path):
    settings = _make_settings(tmp_path, with_data=False)
    detector = IsolationForestDetector(settings=settings)

    with pytest.raises(ModelNotFoundError):
        detector.load()


def test_detector_wrong_feature_count(tmp_path):
    settings = _make_settings(tmp_path)
    train(settings)
    detector = IsolationForestDetector(settings=settings).load()

    with pytest.raises(ValueError):
        detector.predict([1, 2, 3])


def test_predict_endpoint(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from security_analyzer.api.v1.routes import predict as predict_route
    from security_analyzer.main import create_app

    settings = _make_settings(tmp_path)
    monkeypatch.setenv("SA_DATABASE_PATH", str(settings.database_path))
    monkeypatch.setenv("SA_LOG_DIR", str(settings.log_dir))
    monkeypatch.setenv("SA_MODELS_DIR", str(settings.models_dir))

    client = TestClient(create_app())

    # Before training: clear cache so the route attempts a fresh load -> 503.
    predict_route._detector = None
    resp = client.post("/api/v1/predict-anomaly", json={"features": [1, 0, 0, 0, 0, 0]})
    assert resp.status_code == 503

    # Train into the temp models dir, then a fresh prediction should succeed.
    train(settings)
    predict_route._detector = None
    resp = client.post("/api/v1/predict-anomaly", json={"features": [3, 1, 1, 1, 0, 0]})
    assert resp.status_code == 200
    payload = resp.json()
    assert set(payload) == {"anomaly_score", "is_anomaly", "device"}
    assert 0.0 <= payload["anomaly_score"] <= 1.0

    # Dict-keyed input also works.
    resp = client.post(
        "/api/v1/predict-anomaly",
        json={"features": {"failed_auth_count": 40, "distinct_source_ips": 30}},
    )
    assert resp.status_code == 200

    predict_route._detector = None
