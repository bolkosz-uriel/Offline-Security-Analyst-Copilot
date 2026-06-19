"""Core domain models.

These five Pydantic models describe the essential entities that flow through the
system. They double as the contract for the DuckDB tables and the API payloads.

Milestone 1 actively uses ``RawLog`` and ``ParsedLog``. ``Anomaly``, ``Cluster``
and ``Incident`` are defined now so later milestones (anomaly detection,
clustering, LLM summarization) slot in without schema churn.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class LogType(str, Enum):
    """Classification tag for a log source."""

    SYSLOG = "syslog"
    AUTH = "auth"
    JSON = "json"
    UNKNOWN = "unknown"


class RawLog(BaseModel):
    """A log entry in its original, unprocessed state."""

    id: Optional[int] = None
    source_path: str = Field(..., description="Path of the file the log was read from.")
    raw_text: str = Field(..., description="The complete, unparsed log message.")
    timestamp: Optional[datetime] = Field(
        default=None, description="When the log was generated (if known at read time)."
    )
    log_type: LogType = Field(
        default=LogType.UNKNOWN, description="Classification of the log source."
    )


class ParsedLog(BaseModel):
    """Structured data extracted from a :class:`RawLog`."""

    id: Optional[int] = None
    raw_log_id: int = Field(..., description="Foreign key to the originating RawLog.")
    timestamp: Optional[datetime] = Field(
        default=None, description="Timestamp parsed from the raw text."
    )
    hostname: Optional[str] = Field(default=None, description="Originating host.")
    facility: Optional[str] = Field(default=None, description="Syslog facility.")
    severity: Optional[str] = Field(default=None, description="Syslog severity.")
    message_body: dict[str, Any] = Field(
        default_factory=dict,
        description="Key-value pairs of the log's content "
        "(e.g. {'username': 'admin', 'ip_address': '192.168.1.10'}).",
    )


class Anomaly(BaseModel):
    """Result of the anomaly detection process (Milestone 2)."""

    id: Optional[int] = None
    parsed_log_id: int = Field(..., description="Foreign key to the ParsedLog.")
    anomaly_score: float = Field(
        ..., ge=0.0, le=1.0, description="Higher score => more likely an anomaly."
    )
    is_anomaly: bool = Field(
        default=False, description="Whether the log crossed the anomaly threshold."
    )
    detected_at: datetime = Field(default_factory=datetime.utcnow)


class Cluster(BaseModel):
    """A group of related anomalies forming a potential attack pattern (Milestone 3)."""

    id: Optional[int] = None
    cluster_label: int = Field(
        ..., description="Label from the clustering algorithm (-1 for noise/outliers)."
    )
    description: Optional[str] = Field(
        default=None, description="Brief summary of the cluster's characteristics."
    )


class Incident(BaseModel):
    """A complete, human-understandable incident enriched by the LLM (Milestone 4)."""

    id: Optional[int] = None
    cluster_id: int = Field(..., description="Foreign key to the Cluster.")
    summary: Optional[str] = Field(default=None, description="Concise incident summary.")
    attack_chain_timeline: Optional[Any] = Field(
        default=None, description="Sequence of events constituting the attack."
    )
    remediation_steps: Optional[Any] = Field(
        default=None, description="Recommended actions to contain and resolve."
    )
    llm_analysis_metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata about the LLM call (model used, prompt, etc.).",
    )
