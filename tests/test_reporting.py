"""Tests for Milestone 5: PDF incident reporting.

Covers the pure renderer (data in -> PDF file out), the DB fetch of an enriched
incident, the not-analyzed error path, and the ``/export-report`` endpoint
end-to-end (ingest -> train -> cluster -> analyze[mocked LLM] -> export).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from security_analyzer.config import Settings
from security_analyzer.ingestion.pipeline import ingest_directory
from security_analyzer.llm_integration import OllamaClient, analyze_incident
from security_analyzer.ml_pipeline.clustering import fetch_incidents, run_clustering
from security_analyzer.ml_pipeline.detector import IsolationForestDetector
from security_analyzer.ml_pipeline.train import train
from security_analyzer.reporting import (
    IncidentNotAnalyzedError,
    fetch_enriched_incident,
    render_incident_report,
)


SAMPLE_INCIDENT = {
    "incident_id": 1,
    "cluster_id": 1,
    "cluster_label": 1,
    "title": "SSH brute-force against atk hosts",
    "summary": "A burst of failed SSH logins from many IPs targeted several hosts.",
    "severity": "high",
    "confidence": 0.91,
    "description": "Cluster 1: 6 anomalous window(s); dominant failed_auth_count.",
    "attack_chain_timeline": [
        "Attacker scans for exposed SSH services",
        "Repeated failed password attempts for root from many source IPs",
        "Lockout thresholds exceeded across multiple hosts",
    ],
    "remediation_steps": [
        "Block offending source IP ranges at the perimeter firewall",
        "Disable SSH password auth; require keys + MFA",
        "Review auth logs for any successful logins from the same IPs",
    ],
    "metadata": {"model": "llama3.2:1b", "severity": "high"},
    "members": [
        {"anomaly_id": 1, "anomaly_score": 0.98, "hostname": "atk00", "timestamp": "2026-06-18T10:10:00"},
        {"anomaly_id": 2, "anomaly_score": 0.95, "hostname": "atk01", "timestamp": "2026-06-18T10:11:00"},
        {"anomaly_id": 3, "anomaly_score": 0.93, "hostname": "atk02", "timestamp": "2026-06-18T10:12:00"},
    ],
}


# --------------------------------------------------------------------------- #
# Pure renderer
# --------------------------------------------------------------------------- #
def test_render_incident_report_writes_valid_pdf(tmp_path):
    settings = Settings(reports_dir=tmp_path / "reports")
    out = render_incident_report(SAMPLE_INCIDENT, settings)

    assert out.exists()
    assert out.parent == (tmp_path / "reports")
    data = out.read_bytes()
    assert len(data) > 1000  # a real, non-trivial PDF
    assert data[:4] == b"%PDF"  # PDF magic bytes


def test_render_incident_report_custom_filename(tmp_path):
    settings = Settings(reports_dir=tmp_path / "reports")
    out = render_incident_report(SAMPLE_INCIDENT, settings, filename="custom.pdf")
    assert out.name == "custom.pdf"
    assert out.read_bytes()[:4] == b"%PDF"


def test_render_handles_minimal_incident(tmp_path):
    settings = Settings(reports_dir=tmp_path / "reports")
    minimal = {
        "cluster_label": -1,
        "title": "Sparse incident",
        "summary": "",
        "severity": "info",
        "attack_chain_timeline": [],
        "remediation_steps": [],
        "members": [],
        "metadata": {},
    }
    out = render_incident_report(minimal, settings)
    assert out.read_bytes()[:4] == b"%PDF"


# --------------------------------------------------------------------------- #
# Integration: fetch + endpoint
# --------------------------------------------------------------------------- #
def _attack_corpus() -> str:
    lines: list[str] = []
    for i in range(6):
        host = f"web{i:02d}"
        for j in range(3):
            lines.append(
                f"Jun 18 09:0{j}:1{i} {host} sshd[100{j}]: "
                f"Accepted password for alice from 192.168.1.{10 + i} port 5310{j} ssh2"
            )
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
        reports_dir=tmp_path / "reports",
    )


VALID_REPORT_JSON = json.dumps(
    {
        "title": "SSH brute-force",
        "summary": "Failed SSH logins for root and accepted logins for alice "
        "burst from many IPs.",
        "severity": "high",
        "confidence": 0.9,
        "mitre_attack": [
            {
                "technique_id": "T1110",
                "technique_name": "Brute Force",
                "tactic": "Credential Access",
            }
        ],
        "attack_chain": [
            {
                "order": 1,
                "actor": "203.0.113.1",
                "action": "Repeated failed SSH logins",
                "target": "atk00",
                "technique_id": "T1110",
            }
        ],
        "remediation": {
            "immediate_containment": ["block IPs"],
            "investigation": ["review auth logs"],
            "hardening": ["require keys"],
        },
        "affected_assets": ["atk00"],
        "false_positive_likelihood": "low",
        "false_positive_rationale": "Clear brute-force pattern.",
    }
)


class _FakeBackend:
    def chat(self, **kwargs):
        return {"message": {"content": VALID_REPORT_JSON}}


def _prepare_and_analyze(settings: Settings, monkeypatch) -> int:
    ingest_directory(settings.log_dir, settings=settings)
    train(settings)
    detector = IsolationForestDetector(settings=settings, threshold=0.0)
    run_clustering(settings=settings, detector=detector, min_cluster_size=2)
    label = int(fetch_incidents(settings)[0]["cluster_label"])
    monkeypatch.setattr(OllamaClient, "_client", lambda self: _FakeBackend())
    analyze_incident(label, settings=settings)
    return label


def test_fetch_enriched_incident_not_analyzed_raises(tmp_path, monkeypatch):
    settings = _make_settings(tmp_path)
    ingest_directory(settings.log_dir, settings=settings)
    train(settings)
    detector = IsolationForestDetector(settings=settings, threshold=0.0)
    run_clustering(settings=settings, detector=detector, min_cluster_size=2)
    label = int(fetch_incidents(settings)[0]["cluster_label"])
    # Cluster exists but has not been analyzed yet.
    with pytest.raises(IncidentNotAnalyzedError):
        fetch_enriched_incident(settings, label)


def test_fetch_enriched_incident_after_analyze(tmp_path, monkeypatch):
    settings = _make_settings(tmp_path)
    label = _prepare_and_analyze(settings, monkeypatch)
    incident = fetch_enriched_incident(settings, label)
    assert incident["summary"] == (
        "Failed SSH logins for root and accepted logins for alice burst from many IPs."
    )
    # attack_chain_timeline is now DERIVED from the structured attack_chain.
    assert incident["attack_chain_timeline"], "expected a derived timeline"
    assert incident["attack_chain"], "expected the structured attack chain"
    assert any(
        t["technique_id"] == "T1110" for t in incident["mitre_attack"]
    )
    assert incident["remediation"]["immediate_containment"] == ["block IPs"]
    assert incident["attack_type"] in {
        "brute_force", "credential_stuffing", "port_scan", "privilege_escalation",
        "c2_beacon", "web_app_attack", "data_exfiltration", "unknown",
    }
    assert incident["members"], "expected member anomalies"


def test_export_report_endpoint(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from security_analyzer.main import create_app

    settings = _make_settings(tmp_path)
    monkeypatch.setenv("SA_DATABASE_PATH", str(settings.database_path))
    monkeypatch.setenv("SA_LOG_DIR", str(settings.log_dir))
    monkeypatch.setenv("SA_MODELS_DIR", str(settings.models_dir))
    monkeypatch.setenv("SA_REPORTS_DIR", str(settings.reports_dir))

    label = _prepare_and_analyze(settings, monkeypatch)

    client = TestClient(create_app())

    resp = client.get(f"/api/v1/export-report/{label}")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.content[:4] == b"%PDF"
    assert len(resp.content) > 1000

    # Unanalyzed / unknown cluster -> 404 (helpful error, no crash).
    resp = client.get("/api/v1/export-report/999999")
    assert resp.status_code == 404
