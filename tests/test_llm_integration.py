"""Tests for Milestone 4: local LLM structured-output incident enrichment.

The local Ollama runtime is optional and absent in CI, so these tests MOCK the
ollama backend with a deterministic, schema-valid (or deliberately invalid)
response. They cover:
- ``IncidentReportSchema`` validation (valid + invalid payloads),
- ``OllamaClient.summarize_incident`` parsing, unavailability, and bad responses,
- the end-to-end ``analyze_incident`` persistence flow against a temp DuckDB,
- the ``POST /incidents/{label}/analyze`` endpoint (success + 503 when down).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from security_analyzer.config import Settings
from security_analyzer.database import get_connection
from security_analyzer.ingestion.pipeline import ingest_directory
from security_analyzer.database import get_connection
from security_analyzer.llm_integration import (
    IncidentReportSchema,
    OllamaClient,
    OllamaResponseError,
    OllamaUnavailableError,
    Severity,
    analyze_incident,
    classify_attack_type,
    extract_indicators,
)
from security_analyzer.ml_pipeline.detector import IsolationForestDetector
from security_analyzer.ml_pipeline.clustering import fetch_incidents, run_clustering
from security_analyzer.ml_pipeline.train import train


# --------------------------------------------------------------------------- #
# Deterministic fake Ollama backend
# --------------------------------------------------------------------------- #
VALID_REPORT = {
    "title": "SSH brute-force against atk hosts",
    "summary": "Burst of failed SSH logins for root and accepted logins for "
    "alice from many IPs.",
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
            "timestamp": "2026-06-18T10:10:00",
            "actor": "203.0.113.1",
            "action": "Repeated failed password attempts for root",
            "target": "atk00",
            "technique_id": "T1110",
        },
        {
            "order": 2,
            "timestamp": "2026-06-18T10:13:00",
            "actor": "203.0.113.1",
            "action": "Continued brute-force across hosts",
            "target": "atk01",
            "technique_id": "T1110",
        },
    ],
    "remediation": {
        "immediate_containment": [
            "Block the offending source IP ranges at the firewall"
        ],
        "investigation": ["Review auth logs for any successful logins from those IPs"],
        "hardening": [
            "Enforce key-based SSH authentication and disable password auth"
        ],
    },
    "affected_assets": ["atk00", "atk01"],
    "false_positive_likelihood": "low",
    "false_positive_rationale": "Volume and pattern are clearly malicious.",
}


class _FakeBackend:
    """Stands in for ``ollama.Client``; returns a canned chat response."""

    def __init__(self, content: str, *, raise_exc: Exception | None = None) -> None:
        self._content = content
        self._raise_exc = raise_exc
        self.calls: list[dict] = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if self._raise_exc is not None:
            raise self._raise_exc
        return {"message": {"content": self._content}}


def _patch_backend(monkeypatch, content: str, *, raise_exc: Exception | None = None):
    backend = _FakeBackend(content, raise_exc=raise_exc)
    monkeypatch.setattr(OllamaClient, "_client", lambda self: backend)
    return backend


# --------------------------------------------------------------------------- #
# Schema validation
# --------------------------------------------------------------------------- #
def test_schema_accepts_valid_payload():
    report = IncidentReportSchema.model_validate(VALID_REPORT)
    assert report.severity is Severity.HIGH
    assert report.confidence == 0.9
    assert len(report.mitre_attack) == 1
    assert report.mitre_attack[0].technique_id == "T1110"
    assert len(report.attack_chain) == 2
    assert report.attack_chain[0].action.startswith("Repeated failed")
    assert report.remediation.immediate_containment
    # The JSON schema is what we hand Ollama as the `format` constraint.
    schema = IncidentReportSchema.model_json_schema()
    assert schema["type"] == "object"
    assert "summary" in schema["properties"]
    assert "mitre_attack" in schema["properties"]


def test_schema_rejects_invalid_payload():
    # Missing the required `title` is a structural error we do NOT paper over.
    with pytest.raises(ValidationError):
        IncidentReportSchema.model_validate({"summary": "missing title"})
    with pytest.raises(ValidationError):
        IncidentReportSchema.model_validate({})
    # A non-list attack_chain is a structural type error and must still raise.
    with pytest.raises(ValidationError):
        IncidentReportSchema.model_validate(
            {"title": "t", "summary": "s", "attack_chain": "not-a-list"}
        )


def test_schema_coerces_lenient_fields():
    # Small models often return a percentage confidence and capitalized severity;
    # we normalize rather than fail the whole report on cosmetics.
    report = IncidentReportSchema.model_validate(
        {
            "title": "t",
            "summary": "s",
            "severity": "High",
            "confidence": 95,
            "false_positive_likelihood": "LOW",
        }
    )
    assert report.severity is Severity.HIGH
    assert report.confidence == pytest.approx(0.95)

    # Unknown severity word -> MEDIUM fallback; absurd confidence -> clamped;
    # malformed mitre entries dropped rather than failing the whole report.
    report2 = IncidentReportSchema.model_validate(
        {
            "title": "t",
            "summary": "s",
            "severity": "spicy",
            "confidence": 9000,
            "false_positive_likelihood": "maybe",
            "mitre_attack": [None, "junk", {"technique_id": "T1078"}],
        }
    )
    assert report2.severity is Severity.MEDIUM
    assert report2.confidence == 1.0
    assert report2.false_positive_likelihood.value == "low"
    assert len(report2.mitre_attack) == 1
    assert report2.mitre_attack[0].technique_id == "T1078"


# --------------------------------------------------------------------------- #
# OllamaClient.summarize_incident
# --------------------------------------------------------------------------- #
def test_summarize_incident_parses_valid_response(monkeypatch):
    _patch_backend(monkeypatch, json.dumps(VALID_REPORT))
    client = OllamaClient(model="test-model")
    report = client.summarize_incident("some prompt")
    assert isinstance(report, IncidentReportSchema)
    assert report.title == VALID_REPORT["title"]
    assert report.severity is Severity.HIGH


def test_summarize_incident_handles_schema_invalid_response(monkeypatch):
    # Valid JSON, but violates the schema (confidence > 1, no title).
    bad = json.dumps({"summary": "oops", "confidence": 99})
    _patch_backend(monkeypatch, bad)
    client = OllamaClient(model="test-model")
    with pytest.raises(OllamaResponseError):
        client.summarize_incident("prompt")


def test_summarize_incident_handles_non_json_response(monkeypatch):
    _patch_backend(monkeypatch, "I am not JSON at all")
    client = OllamaClient(model="test-model")
    with pytest.raises(OllamaResponseError):
        client.summarize_incident("prompt")


def test_summarize_incident_raises_unavailable_on_connection_error(monkeypatch):
    _patch_backend(
        monkeypatch, json.dumps(VALID_REPORT), raise_exc=ConnectionError("refused")
    )
    client = OllamaClient(model="test-model")
    with pytest.raises(OllamaUnavailableError):
        client.summarize_incident("prompt")


def test_client_forces_cpu_when_no_gpu(monkeypatch):
    backend = _patch_backend(monkeypatch, json.dumps(VALID_REPORT))
    client = OllamaClient(model="test-model")
    # On this offline/CPU machine the client should ask Ollama to stay on CPU.
    if not client.use_gpu:
        client.summarize_incident("prompt")
        assert backend.calls[0]["options"].get("num_gpu") == 0


# --------------------------------------------------------------------------- #
# End-to-end enrichment flow (mocked LLM, real DuckDB)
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


def _prepare_clusters(settings: Settings) -> list[dict]:
    ingest_directory(settings.log_dir, settings=settings)
    train(settings)
    detector = IsolationForestDetector(settings=settings, threshold=0.0)
    run_clustering(settings=settings, detector=detector, min_cluster_size=2)
    return fetch_incidents(settings)


def test_analyze_incident_persists_enriched_report(tmp_path, monkeypatch):
    settings = _make_settings(tmp_path)
    incidents = _prepare_clusters(settings)
    assert incidents, "expected at least one cluster to analyze"
    label = int(incidents[0]["cluster_label"])

    _patch_backend(monkeypatch, json.dumps(VALID_REPORT))
    result = analyze_incident(label, settings=settings)

    assert result["cluster_label"] == label
    assert result["summary"] == VALID_REPORT["summary"]
    assert result["severity"] == "high"

    # Combined contract: deterministic indicators + attack_type + LLM report.
    assert result["attack_type"] in {
        "brute_force", "credential_stuffing", "port_scan", "privilege_escalation",
        "c2_beacon", "web_app_attack", "data_exfiltration", "unknown",
    }
    assert "counts" in result["indicators"]
    report = result["report"]
    assert any(t["technique_id"] == "T1110" for t in report["mitre_attack"])
    assert report["attack_chain"], "expected a non-empty attack chain"
    # The LLM-provided remediation buckets survive into the structured report.
    assert (
        "Block the offending source IP ranges at the firewall"
        in report["remediation"]["immediate_containment"]
    )
    # Flattened back-compat remediation_steps bundles all three buckets.
    assert result["remediation_steps"]

    # Persisted into the incidents table with JSON columns intact.
    conn = get_connection(settings)
    try:
        row = conn.execute(
            """
            SELECT summary, attack_chain_timeline, remediation_steps,
                   llm_analysis_metadata, attack_type, indicators, mitre_attack
            FROM incidents WHERE cluster_id = ?
            """,
            [result["cluster_id"]],
        ).fetchone()
    finally:
        conn.close()

    assert row is not None
    assert row[0] == VALID_REPORT["summary"]
    assert json.loads(row[1]), "derived attack_chain_timeline persisted"
    assert json.loads(row[2]), "flattened remediation_steps persisted"
    meta = json.loads(row[3])
    assert meta["model"] and "prompt" in meta and meta["severity"] == "high"
    assert meta["attack_type"] == row[4]
    assert "counts" in json.loads(row[5])
    assert any(t["technique_id"] == "T1110" for t in json.loads(row[6]))


def test_analyze_incident_is_idempotent(tmp_path, monkeypatch):
    settings = _make_settings(tmp_path)
    incidents = _prepare_clusters(settings)
    label = int(incidents[0]["cluster_label"])
    _patch_backend(monkeypatch, json.dumps(VALID_REPORT))

    analyze_incident(label, settings=settings)
    analyze_incident(label, settings=settings)

    # Re-analysis replaces rather than duplicates.
    conn = get_connection(settings)
    try:
        n = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
    finally:
        conn.close()
    assert n == 1


def test_analyze_incident_invalid_label_raises(tmp_path, monkeypatch):
    from security_analyzer.llm_integration import IncidentNotFoundError

    settings = _make_settings(tmp_path)
    _prepare_clusters(settings)
    _patch_backend(monkeypatch, json.dumps(VALID_REPORT))
    with pytest.raises(IncidentNotFoundError):
        analyze_incident(99999, settings=settings)


# --------------------------------------------------------------------------- #
# Deterministic layer: classify_attack_type + extract_indicators
# --------------------------------------------------------------------------- #
def _indicators(counts=None, signals=None):
    base = {
        "counts": {
            "total_events": 0, "failed_auth": 0, "success_auth": 0,
            "distinct_source_ips": 0, "error_count": 0, "warning_count": 0,
        },
        "signals": {
            "privilege_escalation": False, "web_app_attack": False,
            "data_exfiltration": False, "success_after_failure": False,
            "distinct_ports": 0, "max_ports_per_ip": 0,
        },
    }
    if counts:
        base["counts"].update(counts)
    if signals:
        base["signals"].update(signals)
    return base


def test_classify_attack_type_heuristics():
    # Many failures from a single IP -> brute force.
    assert (
        classify_attack_type(
            _indicators(counts={"failed_auth": 40, "distinct_source_ips": 1})
        )
        == "brute_force"
    )
    # Many failures spread across many IPs -> credential stuffing.
    assert (
        classify_attack_type(
            _indicators(counts={"failed_auth": 40, "distinct_source_ips": 8})
        )
        == "credential_stuffing"
    )
    # Many distinct ports, no auth failures -> port scan.
    assert (
        classify_attack_type(_indicators(signals={"distinct_ports": 30}))
        == "port_scan"
    )
    # Privilege-escalation marker wins over everything.
    assert (
        classify_attack_type(
            _indicators(
                counts={"failed_auth": 40, "distinct_source_ips": 1},
                signals={"privilege_escalation": True},
            )
        )
        == "privilege_escalation"
    )
    # Web markers -> web app attack; nothing notable -> unknown.
    assert (
        classify_attack_type(_indicators(signals={"web_app_attack": True}))
        == "web_app_attack"
    )
    assert classify_attack_type(_indicators()) == "unknown"


def test_extract_indicators_from_cluster(tmp_path):
    settings = _make_settings(tmp_path)
    incidents = _prepare_clusters(settings)
    assert incidents

    conn = get_connection(settings)
    try:
        bundles = [extract_indicators(conn, inc) for inc in incidents]
    finally:
        conn.close()

    # Structure is always well-formed.
    for ind in bundles:
        assert set(ind["counts"]) >= {
            "total_events", "failed_auth", "success_auth",
            "distinct_source_ips", "error_count", "warning_count",
        }
        assert isinstance(ind["source_ips"], list)
        assert isinstance(ind["hosts"], list)

    # The attack corpus is auth-heavy, so at least one cluster surfaces events,
    # source IPs, and failed-auth counts derived from structured fields.
    assert any(ind["counts"]["total_events"] > 0 for ind in bundles)
    assert any(ind["source_ips"] for ind in bundles)
    assert any(ind["counts"]["failed_auth"] > 0 for ind in bundles)


# --------------------------------------------------------------------------- #
# API endpoint
# --------------------------------------------------------------------------- #
def test_analyze_endpoint_success_and_unavailable(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from security_analyzer.main import create_app

    settings = _make_settings(tmp_path)
    monkeypatch.setenv("SA_DATABASE_PATH", str(settings.database_path))
    monkeypatch.setenv("SA_LOG_DIR", str(settings.log_dir))
    monkeypatch.setenv("SA_MODELS_DIR", str(settings.models_dir))
    monkeypatch.setenv("SA_REPORTS_DIR", str(settings.reports_dir))

    incidents = _prepare_clusters(settings)
    label = int(incidents[0]["cluster_label"])

    client = TestClient(create_app())

    # Success path: mocked schema-valid LLM response.
    _patch_backend(monkeypatch, json.dumps(VALID_REPORT))
    resp = client.post(f"/api/v1/incidents/{label}/analyze")
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"] == VALID_REPORT["summary"]
    assert body["cluster_label"] == label

    # Unavailable path: backend raises -> clean 503, not a crash.
    _patch_backend(
        monkeypatch, json.dumps(VALID_REPORT), raise_exc=ConnectionError("down")
    )
    resp = client.post(f"/api/v1/incidents/{label}/analyze")
    assert resp.status_code == 503
    assert "ollama" in resp.json()["detail"].lower()

    # Unknown cluster -> 404.
    _patch_backend(monkeypatch, json.dumps(VALID_REPORT))
    resp = client.post("/api/v1/incidents/424242/analyze")
    assert resp.status_code == 404
