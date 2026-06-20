"""Structured-output contract for LLM incident analysis (Milestone 4 / Hybrid).

``IncidentReportSchema`` is the single source of truth for what we ask the local
LLM to produce. Its JSON schema (``IncidentReportSchema.model_json_schema()``) is
passed to Ollama as the ``format`` argument so the model is *constrained* to emit
JSON matching this shape, which we then validate back into the model. Keeping the
contract in one Pydantic class means the prompt, the LLM's grammar, and our
parsing all stay in lock-step.

The schema is intentionally *rich and prioritized* so the output is actionable
even with small models: a MITRE ATT&CK mapping, a structured attack chain (which
drives the UI's visual attack path), and remediation split into immediate
containment / investigation / hardening. All validators are lenient about the
cosmetic quirks of small models (capitalization, percentages, malformed list
entries) so we degrade gracefully rather than failing the whole report; the
deterministic layer (indicators + attack-type seeds + MITRE baseline) backfills
anything the model leaves weak or empty.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Severity(str, Enum):
    """Analyst-facing severity rating for an incident."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class FalsePositiveLikelihood(str, Enum):
    """How likely the incident is a benign false positive."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class MitreTechnique(BaseModel):
    """A single MITRE ATT&CK technique mapping."""

    model_config = ConfigDict(extra="ignore")

    technique_id: str = Field(
        default="",
        description="MITRE ATT&CK technique id, e.g. 'T1110' or 'T1110.004'.",
    )
    technique_name: str = Field(
        default="",
        description="Human-readable technique name, e.g. 'Brute Force'.",
    )
    tactic: str = Field(
        default="",
        description="ATT&CK tactic, e.g. 'Credential Access'.",
    )


class AttackChainStep(BaseModel):
    """One ordered step in the reconstructed attack chain.

    Rich enough to drive a visual attack path: who (actor) did what (action) to
    whom (target), when (timestamp) and under which technique.
    """

    model_config = ConfigDict(extra="ignore")

    order: int = Field(default=0, description="1-based position in the chain.")
    timestamp: str | None = Field(
        default=None, description="ISO timestamp of the step, if known."
    )
    actor: str | None = Field(
        default=None, description="Source IP or user driving the step, if known."
    )
    action: str = Field(
        default="",
        description="What happened, e.g. 'Repeated failed SSH logins'.",
    )
    target: str | None = Field(
        default=None, description="Targeted host/asset, if known."
    )
    technique_id: str | None = Field(
        default=None, description="MITRE technique id for this step, if applicable."
    )

    @field_validator("order", mode="before")
    @classmethod
    def _coerce_order(cls, value: object) -> object:
        try:
            return int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0


class Remediation(BaseModel):
    """Prioritized remediation guidance, grouped by urgency/phase."""

    model_config = ConfigDict(extra="ignore")

    immediate_containment: list[str] = Field(
        default_factory=list,
        description="Actions to take right now to stop active harm.",
    )
    investigation: list[str] = Field(
        default_factory=list,
        description="Follow-up investigative steps to scope the incident.",
    )
    hardening: list[str] = Field(
        default_factory=list,
        description="Longer-term hardening to prevent recurrence.",
    )


class IncidentReportSchema(BaseModel):
    """The structured incident analysis we expect the LLM to return.

    Field order matters: it nudges the model to reason from a one-line title and
    summary, through severity, MITRE mapping, and the chronological attack chain,
    to prioritized remediation.
    """

    model_config = ConfigDict(extra="ignore")

    title: str = Field(
        ...,
        description="A short, specific headline for the incident "
        "(e.g. 'SSH brute-force from 203.0.113.7 against atk01').",
    )
    summary: str = Field(
        ...,
        description="A concise paragraph citing concrete IOCs (IPs, users, hosts, "
        "timestamps, ports) explaining what happened and why it is suspicious.",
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
    mitre_attack: list[MitreTechnique] = Field(
        default_factory=list,
        description="MITRE ATT&CK techniques observed, confirming/extending the "
        "deterministic baseline.",
    )
    attack_chain: list[AttackChainStep] = Field(
        default_factory=list,
        description="Ordered steps reconstructing how the attack unfolded.",
    )
    remediation: Remediation = Field(
        default_factory=Remediation,
        description="Prioritized remediation: immediate containment, "
        "investigation, and hardening.",
    )
    affected_assets: list[str] = Field(
        default_factory=list,
        description="Hostnames / assets impacted by the incident.",
    )
    false_positive_likelihood: FalsePositiveLikelihood = Field(
        default=FalsePositiveLikelihood.LOW,
        description="How likely this is a benign false positive.",
    )
    false_positive_rationale: str = Field(
        default="",
        description="Short justification for the false-positive likelihood.",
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

    @field_validator("false_positive_likelihood", mode="before")
    @classmethod
    def _coerce_fp(cls, value: object) -> object:
        """Map loose spellings to the low/medium/high enum, defaulting to low."""

        if isinstance(value, str):
            normalized = value.strip().lower()
            valid = {f.value for f in FalsePositiveLikelihood}
            if normalized in valid:
                return normalized
            return FalsePositiveLikelihood.LOW.value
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

    @field_validator("mitre_attack", "attack_chain", mode="before")
    @classmethod
    def _drop_non_dict_entries(cls, value: object) -> object:
        """Tolerate small models that emit ``null`` or stray scalars in lists.

        Keeps only mapping-shaped entries so a single malformed item doesn't sink
        the whole report; structural type errors (e.g. a string instead of a
        list) still raise.
        """

        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
        return value
