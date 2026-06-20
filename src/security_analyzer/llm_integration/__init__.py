"""Local LLM integration via Ollama (Milestone 4).

Runs a small model (e.g. Llama 3.2 1B / Phi-3 mini) locally through Ollama and
uses *structured outputs* constrained by the Pydantic
:class:`~security_analyzer.llm_integration.schemas.IncidentReportSchema` to turn a
cluster of anomalies into a validated incident report. The resolved compute
device is honored (CPU is forced when no GPU is present).

Public surface:
- :class:`IncidentReportSchema` - the LLM output contract.
- :class:`OllamaClient` - the structured-output client.
- :func:`analyze_incident` - the high-level enrichment + persistence flow.
"""

from security_analyzer.llm_integration.client import (
    DEFAULT_HOST,
    DEFAULT_MODEL,
    OllamaClient,
    OllamaError,
    OllamaResponseError,
    OllamaUnavailableError,
    list_models,
)
from security_analyzer.llm_integration.enrichment import (
    IncidentNotFoundError,
    analyze_incident,
    build_prompt,
    fetch_persisted_analyses,
)
from security_analyzer.llm_integration.indicators import (
    ATTACK_TYPES,
    classify_attack_type,
    extract_indicators,
    mitre_baseline,
    remediation_seeds,
)
from security_analyzer.llm_integration.schemas import (
    AttackChainStep,
    FalsePositiveLikelihood,
    IncidentReportSchema,
    MitreTechnique,
    Remediation,
    Severity,
)

__all__ = [
    "IncidentReportSchema",
    "MitreTechnique",
    "AttackChainStep",
    "Remediation",
    "FalsePositiveLikelihood",
    "Severity",
    "OllamaClient",
    "OllamaError",
    "OllamaUnavailableError",
    "OllamaResponseError",
    "DEFAULT_MODEL",
    "DEFAULT_HOST",
    "list_models",
    "analyze_incident",
    "build_prompt",
    "fetch_persisted_analyses",
    "extract_indicators",
    "classify_attack_type",
    "mitre_baseline",
    "remediation_seeds",
    "ATTACK_TYPES",
    "IncidentNotFoundError",
]
