"""PDF incident reporting (Milestone 5).

Turns an LLM-enriched incident (summary, attack-chain timeline, remediation
steps, member anomalies) into a professional, downloadable PDF saved under
``settings.reports_dir``.
"""

from security_analyzer.reporting.report import (
    IncidentNotAnalyzedError,
    fetch_enriched_incident,
    render_incident_report,
)

__all__ = [
    "render_incident_report",
    "fetch_enriched_incident",
    "IncidentNotAnalyzedError",
]
