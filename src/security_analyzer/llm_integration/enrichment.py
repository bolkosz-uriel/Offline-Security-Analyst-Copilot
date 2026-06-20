"""Incident enrichment flow (Milestone 4).

Bridges the clustering output (:func:`fetch_incidents`) and the local LLM. For a
given cluster it gathers the member log evidence, asks the model for a structured
:class:`IncidentReportSchema`, and persists the enriched analysis into the
``incidents`` table so the reporting layer (Milestone 5) can render it.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from security_analyzer.config import Settings, get_settings
from security_analyzer.database import get_connection, init_db
from security_analyzer.llm_integration.client import (
    DEFAULT_HOST,
    DEFAULT_MODEL,
    OllamaClient,
)
from security_analyzer.llm_integration.schemas import IncidentReportSchema
from security_analyzer.ml_pipeline.clustering import fetch_incidents
from security_analyzer.utils.logging_config import get_logger

logger = get_logger(__name__)

# Cap on how many raw log lines we feed the model, to keep prompts small enough
# for a 1B-class SLM context window while still being representative.
MAX_EVIDENCE_LINES = 40


class IncidentNotFoundError(LookupError):
    """Raised when no cluster matches the requested label."""


def _gather_evidence(
    conn: Any, members: list[dict[str, Any]], max_lines: int = MAX_EVIDENCE_LINES
) -> list[str]:
    """Collect representative raw log lines for a cluster's member anomalies.

    Each member points at a representative ``parsed_log_id`` for a
    ``(hostname, hour)`` window; we pull that line plus a few more from the same
    hosts so the model sees concrete evidence rather than just counts.
    """

    parsed_ids = [m["parsed_log_id"] for m in members if m.get("parsed_log_id")]
    hostnames = sorted({m["hostname"] for m in members if m.get("hostname")})

    lines: list[str] = []
    seen: set[str] = set()

    def _add(rows: list[tuple]) -> None:
        for (raw_text,) in rows:
            if raw_text is None:
                continue
            text = str(raw_text).strip()
            if text and text not in seen:
                seen.add(text)
                lines.append(text)

    # 1. The exact representative lines for each anomalous window.
    if parsed_ids:
        placeholders = ", ".join("?" for _ in parsed_ids)
        rep_rows = conn.execute(
            f"""
            SELECT r.raw_text
            FROM parsed_logs p
            JOIN raw_logs r ON r.id = p.raw_log_id
            WHERE p.id IN ({placeholders})
            ORDER BY p.timestamp
            """,
            parsed_ids,
        ).fetchall()
        _add(rep_rows)

    # 2. Additional context lines from the involved hosts, up to the cap.
    if hostnames and len(lines) < max_lines:
        host_placeholders = ", ".join("?" for _ in hostnames)
        remaining = max_lines - len(lines)
        ctx_rows = conn.execute(
            f"""
            SELECT r.raw_text
            FROM parsed_logs p
            JOIN raw_logs r ON r.id = p.raw_log_id
            WHERE p.hostname IN ({host_placeholders})
            ORDER BY p.timestamp
            LIMIT ?
            """,
            [*hostnames, remaining * 3],
        ).fetchall()
        _add(ctx_rows)

    return lines[:max_lines]


def build_prompt(incident: dict[str, Any], evidence: list[str]) -> str:
    """Build the user prompt describing a cluster and its log evidence."""

    hostnames = sorted({m["hostname"] for m in incident["members"] if m.get("hostname")})
    header = [
        f"Cluster label: {incident['cluster_label']}",
        f"Heuristic description: {incident.get('description') or 'n/a'}",
        f"Number of anomalous windows: {incident['count']}",
        f"Hosts involved: {', '.join(hostnames) if hostnames else 'unknown'}",
    ]
    evidence_block = (
        "\n".join(f"- {line}" for line in evidence)
        if evidence
        else "(no raw log lines available)"
    )
    return (
        "Analyze the following cluster of anomalous security events and produce a "
        "structured incident report.\n\n"
        + "\n".join(header)
        + "\n\nRaw log evidence:\n"
        + evidence_block
    )


def _get_incident_by_label(
    settings: Settings, cluster_label: int
) -> dict[str, Any]:
    incidents = fetch_incidents(settings)
    for inc in incidents:
        if int(inc["cluster_label"]) == int(cluster_label):
            return inc
    raise IncidentNotFoundError(
        f"No cluster found with label {cluster_label}. Run clustering first."
    )


def _persist_incident(
    settings: Settings,
    cluster_id: int,
    report: IncidentReportSchema,
    metadata: dict[str, Any],
) -> int:
    """Upsert the enriched analysis for ``cluster_id`` into ``incidents``."""

    conn = get_connection(settings)
    try:
        conn.execute("DELETE FROM incidents WHERE cluster_id = ?", [cluster_id])
        new_id = conn.execute(
            """
            INSERT INTO incidents
                (cluster_id, summary, attack_chain_timeline,
                 remediation_steps, llm_analysis_metadata)
            VALUES (?, ?, ?, ?, ?)
            RETURNING id
            """,
            [
                cluster_id,
                report.summary,
                json.dumps(report.attack_chain_timeline),
                json.dumps(report.remediation_steps),
                json.dumps(metadata),
            ],
        ).fetchone()[0]
        conn.commit()
        return int(new_id)
    finally:
        conn.close()


def analyze_incident(
    cluster_label: int,
    settings: Settings | None = None,
    *,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    """Enrich a single cluster with an LLM-generated incident report.

    Fetches the cluster's evidence, calls the LLM for a structured report,
    persists it, and returns a JSON-serializable summary of what was stored.

    Raises
    ------
    IncidentNotFoundError
        If ``cluster_label`` does not match any cluster.
    OllamaUnavailableError / OllamaResponseError
        Propagated from the client; the API layer maps these to clean HTTP errors.
    """

    settings = settings or get_settings()
    init_db(settings)

    incident = _get_incident_by_label(settings, cluster_label)
    cluster_id = int(incident["cluster_id"])

    conn = get_connection(settings)
    try:
        evidence = _gather_evidence(conn, incident["members"])
    finally:
        conn.close()

    prompt = build_prompt(incident, evidence)
    client = client or OllamaClient(
        model=getattr(settings, "ollama_model", None) or DEFAULT_MODEL,
        host=getattr(settings, "ollama_host", None) or DEFAULT_HOST,
    )

    logger.info(
        "Requesting LLM analysis for cluster_label=%s (model=%s, evidence_lines=%d)",
        cluster_label,
        client.model,
        len(evidence),
    )
    report = client.summarize_incident(prompt)

    metadata = {
        "model": client.model,
        "host": client.host,
        "device": client.device.resolved,
        "prompt": prompt,
        "title": report.title,
        "severity": report.severity.value,
        "confidence": report.confidence,
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "evidence_line_count": len(evidence),
    }
    incident_id = _persist_incident(settings, cluster_id, report, metadata)

    logger.info(
        "Persisted incident id=%d for cluster_label=%s (severity=%s).",
        incident_id,
        cluster_label,
        report.severity.value,
    )

    return {
        "incident_id": incident_id,
        "cluster_id": cluster_id,
        "cluster_label": int(cluster_label),
        "title": report.title,
        "summary": report.summary,
        "severity": report.severity.value,
        "confidence": report.confidence,
        "attack_chain_timeline": report.attack_chain_timeline,
        "remediation_steps": report.remediation_steps,
        "llm_analysis_metadata": metadata,
    }
