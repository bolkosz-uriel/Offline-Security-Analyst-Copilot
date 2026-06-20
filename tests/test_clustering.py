"""Tests for the Milestone 3 attack-pattern clustering pipeline.

Covers the pure HDBSCAN clustering function (synthetic groups + noise, plus the
tiny-input edge cases) and the full end-to-end flow against a temp DuckDB:
ingest -> train -> score -> persist anomalies -> cluster -> fetch incidents,
including the API endpoints.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from security_analyzer.config import Settings
from security_analyzer.database import get_connection
from security_analyzer.ingestion.pipeline import ingest_directory
from security_analyzer.ml_pipeline.clustering import (
    NOISE_LABEL,
    cluster_feature_matrix,
    fetch_incidents,
    run_clustering,
)
from security_analyzer.ml_pipeline.detector import IsolationForestDetector
from security_analyzer.ml_pipeline.train import train


# --------------------------------------------------------------------------- #
# Unit tests: the pure clustering function
# --------------------------------------------------------------------------- #
def test_cluster_two_obvious_groups_plus_noise():
    rng = np.random.default_rng(42)

    # Group A: quiet windows. Group B: loud "attack" windows, far away.
    group_a = np.array([3, 1, 1, 1, 0, 0], dtype=np.float64) + rng.normal(
        0, 0.1, size=(6, 6)
    )
    group_b = np.array([500, 480, 1, 300, 200, 50], dtype=np.float64) + rng.normal(
        0, 0.5, size=(6, 6)
    )
    # A lone outlier far from both groups.
    outlier = np.array([[5000, 10, 9000, 5, 4000, 4000]], dtype=np.float64)

    matrix = np.vstack([group_a, group_b, outlier])
    labels = cluster_feature_matrix(matrix, min_cluster_size=3)

    a_labels = labels[:6]
    b_labels = labels[6:12]

    # Each group is internally consistent...
    assert len(set(a_labels)) == 1
    assert len(set(b_labels)) == 1
    # ...the two groups are distinct, non-noise clusters...
    assert a_labels[0] != NOISE_LABEL
    assert b_labels[0] != NOISE_LABEL
    assert a_labels[0] != b_labels[0]
    # ...and exactly two real clusters were found.
    n_clusters = len({l for l in labels if l != NOISE_LABEL})
    assert n_clusters == 2


def test_cluster_tiny_inputs_are_all_noise():
    # Empty input -> empty labels, no crash.
    empty = np.empty((0, 6), dtype=np.float64)
    assert cluster_feature_matrix(empty).shape == (0,)

    # Single row -> all noise (HDBSCAN can't form a cluster from one point).
    single = np.array([[1, 2, 3, 4, 5, 6]], dtype=np.float64)
    labels = cluster_feature_matrix(single)
    assert labels.tolist() == [NOISE_LABEL]


# --------------------------------------------------------------------------- #
# Integration test helpers
# --------------------------------------------------------------------------- #
def _attack_corpus() -> str:
    """Build a syslog corpus with several normal hosts and a few attack hosts.

    Each ``(hostname, hour)`` becomes one feature window, so varying hostnames
    yields a population large enough for HDBSCAN to cluster.
    """

    lines: list[str] = []
    # Normal hosts: a couple of successful logins each (quiet windows).
    for i in range(6):
        host = f"web{i:02d}"
        for j in range(3):
            lines.append(
                f"Jun 18 09:0{j}:1{i} {host} sshd[100{j}]: "
                f"Accepted password for alice from 192.168.1.{10 + i} port 5310{j} ssh2"
            )
    # Attack hosts: brute-force bursts from many distinct IPs (loud windows).
    for i in range(3):
        host = f"atk{i:02d}"
        for j in range(25):
            lines.append(
                f"Jun 18 10:1{i}:{j:02d} {host} sshd[200{j}]: "
                f"Failed password for invalid user root from 203.0.113.{j} port 6{j:03d} ssh2"
            )
    return "\n".join(lines) + "\n"


def _make_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "auth.log").write_text(_attack_corpus(), encoding="utf-8")
    return Settings(
        database_path=tmp_path / "test.duckdb",
        log_dir=data_dir,
        models_dir=tmp_path / "models",
    )


# --------------------------------------------------------------------------- #
# Integration tests: end-to-end flow + API
# --------------------------------------------------------------------------- #
def test_run_clustering_end_to_end(tmp_path):
    settings = _make_settings(tmp_path)
    ingest_directory(settings.log_dir, settings=settings)
    train(settings)

    # Low threshold so windows are deterministically flagged, exercising the
    # full persist -> cluster -> incidents path regardless of model calibration.
    detector = IsolationForestDetector(settings=settings, threshold=0.0)
    result = run_clustering(settings=settings, detector=detector, min_cluster_size=2)

    assert result.windows_scored > 0
    assert result.anomalies_found > 0
    assert result.n_clusters + result.n_noise >= 1

    conn = get_connection(settings)
    try:
        n_anomalies = conn.execute("SELECT COUNT(*) FROM anomalies").fetchone()[0]
        n_clusters = conn.execute("SELECT COUNT(*) FROM clusters").fetchone()[0]
        # Every persisted anomaly got a cluster assignment.
        n_unassigned = conn.execute(
            "SELECT COUNT(*) FROM anomalies WHERE cluster_id IS NULL"
        ).fetchone()[0]
    finally:
        conn.close()

    assert n_anomalies == result.anomalies_found
    assert n_clusters >= 1
    assert n_unassigned == 0


def test_run_clustering_is_idempotent(tmp_path):
    settings = _make_settings(tmp_path)
    ingest_directory(settings.log_dir, settings=settings)
    train(settings)
    detector = IsolationForestDetector(settings=settings, threshold=0.0)

    first = run_clustering(settings=settings, detector=detector)
    second = run_clustering(settings=settings, detector=detector)

    # Re-running replaces (does not accumulate) prior state.
    assert first.anomalies_found == second.anomalies_found

    conn = get_connection(settings)
    try:
        n_anomalies = conn.execute("SELECT COUNT(*) FROM anomalies").fetchone()[0]
    finally:
        conn.close()
    assert n_anomalies == second.anomalies_found


def test_fetch_incidents_structure(tmp_path):
    settings = _make_settings(tmp_path)
    ingest_directory(settings.log_dir, settings=settings)
    train(settings)
    detector = IsolationForestDetector(settings=settings, threshold=0.0)
    result = run_clustering(settings=settings, detector=detector)

    incidents = fetch_incidents(settings)

    assert len(incidents) >= 1
    total_members = 0
    for inc in incidents:
        assert set(inc) >= {
            "cluster_label",
            "description",
            "count",
            "members",
            "is_noise",
        }
        assert isinstance(inc["description"], str) and inc["description"]
        assert inc["count"] == len(inc["members"])
        total_members += inc["count"]
        for member in inc["members"]:
            assert set(member) >= {"anomaly_id", "anomaly_score", "hostname"}
            assert 0.0 <= member["anomaly_score"] <= 1.0

    # Members across all incidents account for every persisted anomaly.
    assert total_members == result.anomalies_found


def test_incidents_endpoint(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from security_analyzer.main import create_app

    settings = _make_settings(tmp_path)
    monkeypatch.setenv("SA_DATABASE_PATH", str(settings.database_path))
    monkeypatch.setenv("SA_LOG_DIR", str(settings.log_dir))
    monkeypatch.setenv("SA_MODELS_DIR", str(settings.models_dir))

    client = TestClient(create_app())

    # No model yet -> clustering trigger returns 503 (not a crash).
    resp = client.post("/api/v1/cluster")
    assert resp.status_code == 503

    # No clusters yet -> incidents is an empty list.
    resp = client.get("/api/v1/incidents")
    assert resp.status_code == 200
    assert resp.json() == []

    # Ingest + train, then the clustering trigger should succeed.
    ingest_directory(settings.log_dir, settings=settings)
    train(settings)

    resp = client.post("/api/v1/cluster", params={"min_cluster_size": 2})
    assert resp.status_code == 200
    summary = resp.json()
    assert summary["windows_scored"] > 0

    resp = client.get("/api/v1/incidents")
    assert resp.status_code == 200
    incidents = resp.json()
    assert isinstance(incidents, list)
    if summary["anomalies_found"] > 0:
        assert len(incidents) >= 1
        assert "cluster_label" in incidents[0]
