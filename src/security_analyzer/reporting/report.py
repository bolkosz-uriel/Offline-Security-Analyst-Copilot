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
                c.cluster_label, c.description,
                i.title, i.severity, i.confidence, i.attack_type, i.indicators,
                i.mitre_attack, i.attack_chain, i.remediation, i.affected_assets,
                i.false_positive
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
            title_col,
            severity_col,
            confidence_col,
            attack_type_col,
            indicators_json,
            mitre_json,
            attack_chain_json,
            remediation_obj_json,
            affected_assets_json,
            false_positive_json,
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
        false_positive = _loads(false_positive_json) or {}
        return {
            "incident_id": int(incident_id),
            "cluster_id": int(cluster_id),
            "cluster_label": int(label),
            "description": description or "",
            "summary": summary or "",
            "attack_chain_timeline": _loads(timeline_json) or [],
            "remediation_steps": _loads(remediation_json) or [],
            "title": title_col
            or metadata.get("title")
            or f"Incident for cluster {label}",
            "severity": severity_col or metadata.get("severity", "medium"),
            "confidence": confidence_col
            if confidence_col is not None
            else metadata.get("confidence"),
            "attack_type": attack_type_col or metadata.get("attack_type") or "unknown",
            "indicators": _loads(indicators_json) or {},
            "mitre_attack": _loads(mitre_json) or [],
            "attack_chain": _loads(attack_chain_json) or [],
            "remediation": _loads(remediation_obj_json) or {},
            "affected_assets": _loads(affected_assets_json) or [],
            "false_positive_likelihood": false_positive.get("likelihood"),
            "false_positive_rationale": false_positive.get("rationale"),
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

    # --- Classification & MITRE ATT&CK -----------------------------------
    attack_type = str(incident.get("attack_type") or "unknown")
    story.append(Paragraph("Classification &amp; MITRE ATT&amp;CK", styles["h2"]))
    story.append(
        Paragraph(
            f"<b>Attack type:</b> {_esc(attack_type.replace('_', ' ').title())}",
            styles["body"],
        )
    )
    techniques = incident.get("mitre_attack") or []
    if techniques:
        story.append(
            ListFlowable(
                [
                    ListItem(
                        Paragraph(
                            f"<b>{_esc(t.get('technique_id', ''))}</b> "
                            f"{_esc(t.get('technique_name', ''))} "
                            f"<i>({_esc(t.get('tactic', ''))})</i>",
                            styles["item"],
                        )
                    )
                    for t in techniques
                    if isinstance(t, dict)
                ],
                bulletType="bullet",
                leftIndent=18,
            )
        )
    else:
        story.append(Paragraph("No techniques mapped.", styles["body"]))

    # --- Indicators / IOCs -----------------------------------------------
    indicators = incident.get("indicators") or {}
    if indicators:
        story.append(Paragraph("Indicators of Compromise", styles["h2"]))
        counts = indicators.get("counts", {}) or {}
        tw = indicators.get("time_window", {}) or {}

        def _pairs(items: list, key: str) -> str:
            return (
                ", ".join(
                    f"{i.get(key)} ({i.get('count')})"
                    for i in items[:5]
                    if isinstance(i, dict)
                )
                or "none"
            )

        ioc_rows = [
            ["Time window", f"{tw.get('start') or '?'}  ->  {tw.get('end') or '?'}"],
            ["Affected hosts", ", ".join(indicators.get("hosts") or []) or "unknown"],
            ["Top source IPs", _pairs(indicators.get("source_ips", []), "ip")],
            ["Top target users", _pairs(indicators.get("target_users", []), "user")],
            ["Top ports", _pairs(indicators.get("ports", []), "port")],
            [
                "Event counts",
                "total={total_events}, failed_auth={failed_auth}, "
                "success_auth={success_auth}, distinct_ips={distinct_source_ips}, "
                "errors={error_count}, warnings={warning_count}".format(
                    **{
                        **{
                            "total_events": 0, "failed_auth": 0, "success_auth": 0,
                            "distinct_source_ips": 0, "error_count": 0,
                            "warning_count": 0,
                        },
                        **counts,
                    }
                ),
            ],
        ]
        ioc_table = Table(
            [
                [Paragraph(f"<b>{_esc(k)}</b>", styles["item"]),
                 Paragraph(_esc(v), styles["item"])]
                for k, v in ioc_rows
            ],
            colWidths=[1.6 * inch, 5.0 * inch],
        )
        ioc_table.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
                    ("ROWBACKGROUNDS", (0, 0), (-1, -1),
                     [colors.white, colors.HexColor("#f3f4f6")]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(ioc_table)
        notable = indicators.get("notable_events") or []
        if notable:
            story.append(Spacer(1, 6))
            story.append(Paragraph("<i>Notable events:</i>", styles["body"]))
            story.append(
                ListFlowable(
                    [ListItem(Paragraph(_esc(n), styles["item"])) for n in notable],
                    bulletType="bullet",
                    leftIndent=18,
                )
            )

    # --- Attack chain -----------------------------------------------------
    story.append(Paragraph("Attack Chain", styles["h2"]))
    attack_chain = incident.get("attack_chain") or []
    timeline = incident.get("attack_chain_timeline") or []
    if attack_chain:
        chain_items = []
        for step in attack_chain:
            if not isinstance(step, dict):
                continue
            actor = step.get("actor")
            target = step.get("target")
            tid = step.get("technique_id")
            text = _esc(step.get("action") or "activity")
            prefix = f"<b>{_esc(actor)}</b> " if actor else ""
            suffix = f" &rarr; {_esc(target)}" if target else ""
            tech = f" <i>[{_esc(tid)}]</i>" if tid else ""
            ts = step.get("timestamp")
            ts_txt = f"<font color='#6b7280'>{_esc(ts)} </font>" if ts else ""
            chain_items.append(
                ListItem(
                    Paragraph(f"{ts_txt}{prefix}{text}{suffix}{tech}", styles["item"]),
                    value=step.get("order") or (len(chain_items) + 1),
                )
            )
        story.append(ListFlowable(chain_items, bulletType="1", leftIndent=18))
    elif timeline:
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
        story.append(Paragraph("No attack chain reconstructed.", styles["body"]))

    # --- Prioritized remediation -----------------------------------------
    story.append(Paragraph("Recommended Remediation", styles["h2"]))
    remediation = incident.get("remediation") or {}
    rem_sections = [
        ("Immediate Containment", remediation.get("immediate_containment")),
        ("Investigation", remediation.get("investigation")),
        ("Hardening", remediation.get("hardening")),
    ]
    has_structured = any(items for _, items in rem_sections)
    if has_structured:
        for heading, items in rem_sections:
            if not items:
                continue
            story.append(Paragraph(f"<b>{_esc(heading)}</b>", styles["body"]))
            story.append(
                ListFlowable(
                    [ListItem(Paragraph(_esc(s), styles["item"])) for s in items],
                    bulletType="bullet",
                    leftIndent=18,
                )
            )
    else:
        flat = incident.get("remediation_steps") or []
        if flat:
            story.append(
                ListFlowable(
                    [ListItem(Paragraph(_esc(s), styles["item"])) for s in flat],
                    bulletType="bullet",
                    leftIndent=18,
                )
            )
        else:
            story.append(Paragraph("No remediation steps provided.", styles["body"]))

    # --- False-positive assessment ---------------------------------------
    fp_likelihood = incident.get("false_positive_likelihood")
    fp_rationale = incident.get("false_positive_rationale")
    if fp_likelihood or fp_rationale:
        story.append(Paragraph("False-Positive Assessment", styles["h2"]))
        story.append(
            Paragraph(
                f"<b>Likelihood:</b> {_esc(str(fp_likelihood or 'n/a').upper())}. "
                f"{_esc(fp_rationale or '')}",
                styles["body"],
            )
        )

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
