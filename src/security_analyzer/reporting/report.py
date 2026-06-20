"""Render LLM-enriched incidents into professional PDF reports (Milestone 5).

``fetch_enriched_incident`` pulls a previously analyzed incident (the Milestone 4
output stored in the ``incidents`` table) together with its cluster description
and member anomalies. ``render_incident_report`` lays that data out as a polished
PDF using ReportLab's high-level Platypus API and writes it under
``settings.reports_dir``.

The renderer is pure (data in -> file out) so it is trivially unit-testable
without a database or an LLM.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from security_analyzer.config import Settings, get_settings
from security_analyzer.database import get_connection, init_db
from security_analyzer.utils.logging_config import get_logger

logger = get_logger(__name__)

# Severity -> accent color for the report header band.
_SEVERITY_COLORS = {
    "critical": colors.HexColor("#7f1d1d"),
    "high": colors.HexColor("#b91c1c"),
    "medium": colors.HexColor("#b45309"),
    "low": colors.HexColor("#2563eb"),
    "info": colors.HexColor("#374151"),
}


class IncidentNotAnalyzedError(LookupError):
    """Raised when a cluster has no stored LLM analysis yet (run /analyze first)."""


def _loads(value: Any) -> Any:
    """Best-effort JSON decode for DuckDB JSON columns (str or already-parsed)."""

    if value is None:
        return None
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


def fetch_enriched_incident(
    settings: Settings, cluster_label: int
) -> dict[str, Any]:
    """Load a stored, LLM-enriched incident by its cluster label.

    Returns a JSON-serializable dict with the incident analysis, cluster context,
    and member anomalies. Raises :class:`IncidentNotAnalyzedError` if the cluster
    exists but has not been analyzed, or if no such cluster exists.
    """

    init_db(settings)
    conn = get_connection(settings)
    try:
        row = conn.execute(
            """
            SELECT
                i.id, i.cluster_id, i.summary, i.attack_chain_timeline,
                i.remediation_steps, i.llm_analysis_metadata,
                c.cluster_label, c.description
            FROM incidents i
            JOIN clusters c ON c.id = i.cluster_id
            WHERE c.cluster_label = ?
            """,
            [int(cluster_label)],
        ).fetchone()

        if row is None:
            raise IncidentNotAnalyzedError(
                f"No analyzed incident for cluster_label={cluster_label}. "
                f"Run POST /api/v1/incidents/{cluster_label}/analyze first."
            )

        (
            incident_id,
            cluster_id,
            summary,
            timeline_json,
            remediation_json,
            metadata_json,
            label,
            description,
        ) = row

        members = conn.execute(
            """
            SELECT a.id, a.anomaly_score, p.hostname, p.timestamp
            FROM anomalies a
            LEFT JOIN parsed_logs p ON p.id = a.parsed_log_id
            WHERE a.cluster_id = ?
            ORDER BY a.anomaly_score DESC
            """,
            [cluster_id],
        ).fetchall()

        member_list = [
            {
                "anomaly_id": int(m[0]),
                "anomaly_score": float(m[1]),
                "hostname": m[2] or "unknown",
                "timestamp": m[3].isoformat()
                if isinstance(m[3], datetime)
                else (m[3] or ""),
            }
            for m in members
        ]

        metadata = _loads(metadata_json) or {}
        return {
            "incident_id": int(incident_id),
            "cluster_id": int(cluster_id),
            "cluster_label": int(label),
            "description": description or "",
            "summary": summary or "",
            "attack_chain_timeline": _loads(timeline_json) or [],
            "remediation_steps": _loads(remediation_json) or [],
            "title": metadata.get("title")
            or f"Incident for cluster {label}",
            "severity": metadata.get("severity", "medium"),
            "confidence": metadata.get("confidence"),
            "metadata": metadata,
            "members": member_list,
        }
    finally:
        conn.close()


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontSize=20,
            leading=24,
            spaceAfter=6,
            textColor=colors.HexColor("#111827"),
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=base["Normal"],
            fontSize=10,
            textColor=colors.HexColor("#6b7280"),
            spaceAfter=10,
        ),
        "h2": ParagraphStyle(
            "SectionHeading",
            parent=base["Heading2"],
            fontSize=13,
            spaceBefore=14,
            spaceAfter=6,
            textColor=colors.HexColor("#1f2937"),
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontSize=10.5,
            leading=15,
            alignment=TA_LEFT,
        ),
        "item": ParagraphStyle(
            "Item",
            parent=base["Normal"],
            fontSize=10.5,
            leading=15,
        ),
        "badge": ParagraphStyle(
            "Badge",
            parent=base["Normal"],
            fontSize=11,
            textColor=colors.white,
        ),
    }
    return styles


def _esc(text: Any) -> str:
    """Escape text for ReportLab paragraph mini-markup."""

    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def render_incident_report(
    incident: dict[str, Any],
    settings: Settings | None = None,
    *,
    filename: str | None = None,
) -> Path:
    """Render ``incident`` to a PDF under ``settings.reports_dir`` and return it.

    Parameters
    ----------
    incident:
        Enriched incident dict (see :func:`fetch_enriched_incident`).
    settings:
        Application settings; ``reports_dir`` is created if missing.
    filename:
        Optional output file name; defaults to ``incident_cluster_<label>.pdf``.
    """

    settings = settings or get_settings()
    reports_dir = Path(settings.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    label = incident.get("cluster_label", "x")
    out_path = reports_dir / (filename or f"incident_cluster_{label}.pdf")

    styles = _styles()
    severity = str(incident.get("severity", "medium")).lower()
    accent = _SEVERITY_COLORS.get(severity, _SEVERITY_COLORS["medium"])

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=LETTER,
        title=str(incident.get("title", "Incident Report")),
        author="Offline Security Analyst Copilot",
        leftMargin=0.9 * inch,
        rightMargin=0.9 * inch,
        topMargin=0.8 * inch,
        bottomMargin=0.8 * inch,
    )

    story: list[Any] = []

    # --- Header -----------------------------------------------------------
    story.append(Paragraph(_esc(incident.get("title", "Incident Report")), styles["title"]))
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    story.append(
        Paragraph(
            f"Offline Security Analyst Copilot &middot; Cluster label "
            f"{_esc(label)} &middot; Generated {generated}",
            styles["subtitle"],
        )
    )

    # Severity / confidence band as a one-row table for color.
    confidence = incident.get("confidence")
    conf_text = (
        f"{float(confidence) * 100:.0f}%" if isinstance(confidence, (int, float)) else "n/a"
    )
    badge = Table(
        [[
            Paragraph(f"<b>SEVERITY:</b> {_esc(severity.upper())}", styles["badge"]),
            Paragraph(f"<b>CONFIDENCE:</b> {_esc(conf_text)}", styles["badge"]),
            Paragraph(
                f"<b>ANOMALIES:</b> {len(incident.get('members', []))}",
                styles["badge"],
            ),
        ]],
        colWidths=[2.3 * inch, 2.3 * inch, 2.2 * inch],
    )
    badge.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), accent),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(badge)
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#e5e7eb")))

    # --- Summary ----------------------------------------------------------
    story.append(Paragraph("Executive Summary", styles["h2"]))
    story.append(
        Paragraph(
            _esc(incident.get("summary") or "No summary available."), styles["body"]
        )
    )
    if incident.get("description"):
        story.append(Spacer(1, 6))
        story.append(
            Paragraph(
                f"<i>Heuristic signature:</i> {_esc(incident['description'])}",
                styles["body"],
            )
        )

    # --- Attack chain timeline -------------------------------------------
    story.append(Paragraph("Attack Chain Timeline", styles["h2"]))
    timeline = incident.get("attack_chain_timeline") or []
    if timeline:
        story.append(
            ListFlowable(
                [
                    ListItem(Paragraph(_esc(step), styles["item"]), value=idx + 1)
                    for idx, step in enumerate(timeline)
                ],
                bulletType="1",
                leftIndent=18,
            )
        )
    else:
        story.append(Paragraph("No timeline reconstructed.", styles["body"]))

    # --- Remediation steps ------------------------------------------------
    story.append(Paragraph("Recommended Remediation", styles["h2"]))
    remediation = incident.get("remediation_steps") or []
    if remediation:
        story.append(
            ListFlowable(
                [
                    ListItem(Paragraph(_esc(step), styles["item"]))
                    for step in remediation
                ],
                bulletType="bullet",
                leftIndent=18,
            )
        )
    else:
        story.append(Paragraph("No remediation steps provided.", styles["body"]))

    # --- Member anomalies table ------------------------------------------
    story.append(Paragraph("Member Anomalies (Evidence)", styles["h2"]))
    members = incident.get("members") or []
    table_data = [["#", "Host", "Timestamp", "Anomaly score"]]
    for i, m in enumerate(members, start=1):
        table_data.append(
            [
                str(i),
                _esc(m.get("hostname", "unknown")),
                _esc(m.get("timestamp", "")),
                f"{float(m.get('anomaly_score', 0.0)):.3f}",
            ]
        )
    if not members:
        table_data.append(["-", "no member anomalies", "", ""])

    anomalies_table = Table(
        table_data,
        colWidths=[0.4 * inch, 1.6 * inch, 3.0 * inch, 1.6 * inch],
        repeatRows=1,
    )
    anomalies_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f4f6")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(anomalies_table)

    # --- Footer / provenance ---------------------------------------------
    meta = incident.get("metadata") or {}
    model = meta.get("model", "unknown")
    story.append(Spacer(1, 16))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#e5e7eb")))
    story.append(
        Paragraph(
            f"Generated by the Offline Security Analyst Copilot. LLM analysis model: "
            f"<b>{_esc(model)}</b>. This report was produced fully offline.",
            styles["subtitle"],
        )
    )

    doc.build(story)
    logger.info(
        "Rendered incident report for cluster_label=%s -> %s (%d bytes).",
        label,
        out_path,
        out_path.stat().st_size if out_path.exists() else 0,
    )
    return out_path
