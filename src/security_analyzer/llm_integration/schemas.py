"""Structured-output contract for LLM incident analysis (Milestone 4).

``IncidentReportSchema`` is the single source of truth for what we ask the local
LLM to produce. Its JSON schema (``IncidentReportSchema.model_json_schema()``) is
passed to Ollama as the ``format`` argument so the model is *constrained* to emit
JSON matching this shape, which we then validate back into the model. Keeping the
contract in one Pydantic class means the prompt, the LLM's grammar, and our
parsing all stay in lock-step.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator


class Severity(str, Enum):
    """Analyst-facing severity rating for an incident."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class IncidentReportSchema(BaseModel):
    """The structured incident analysis we expect the LLM to return.

    Field order matters: it nudges the model to reason from a one-line title and
    summary, through the chronological attack chain, to concrete remediation.
    """

    title: str = Field(
        ...,
        description="A short, specific headline for the incident "
        "(e.g. 'SSH brute-force from multiple IPs against atk01').",
    )
    summary: str = Field(
        ...,
        description="A concise paragraph explaining what happened, which host(s) "
        "were involved, and why it is suspicious.",
    )
    severity: Severity = Field(
        default=Severity.MEDIUM,
        description="Overall severity rating for the incident.",
    )
    confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="The model's confidence in this assessment, from 0.0 to 1.0.",
    )
    attack_chain_timeline: list[str] = Field(
        default_factory=list,
        description="Ordered list of events describing how the attack unfolded, "
        "each entry a short human-readable step.",
    )
    remediation_steps: list[str] = Field(
        default_factory=list,
        description="Ordered, actionable steps a responder should take to contain "
        "and resolve the incident.",
    )

    @field_validator("severity", mode="before")
    @classmethod
    def _coerce_severity(cls, value: object) -> object:
        """Be lenient about how small models spell severity.

        SLMs frequently return ``"High"``/``"HIGH"`` or an unknown word; map what
        we can to the enum and fall back to MEDIUM rather than failing the whole
        report on a cosmetic mismatch.
        """

        if isinstance(value, str):
            normalized = value.strip().lower()
            valid = {s.value for s in Severity}
            if normalized in valid:
                return normalized
            return Severity.MEDIUM.value
        return value

    @field_validator("confidence", mode="before")
    @classmethod
    def _coerce_confidence(cls, value: object) -> object:
        """Normalize confidence into ``[0, 1]``.

        Small models often emit a percentage (e.g. ``95``) instead of a 0-1
        probability; interpret values in ``(1, 100]`` as percentages and clamp
        anything outside the range. Non-numeric input falls back to ``0.5``.
        """

        try:
            num = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0.5
        if num > 1.0:
            num = num / 100.0 if num <= 100.0 else 1.0
        if num < 0.0:
            num = 0.0
        return num
