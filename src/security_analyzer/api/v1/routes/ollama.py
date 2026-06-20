"""Ollama model discovery endpoint.

``GET /api/v1/ollama/models`` lists the models available in the local Ollama
runtime so the UI can let the analyst pick which one drives incident analysis.
When Ollama is unreachable it degrades gracefully, returning an empty list with
``available: false`` (and still the configured default) rather than erroring.
"""

from __future__ import annotations

from fastapi import APIRouter

from security_analyzer.config import get_settings
from security_analyzer.llm_integration import (
    DEFAULT_MODEL,
    OllamaUnavailableError,
    list_models,
)
from security_analyzer.llm_integration.client import DEFAULT_HOST
from security_analyzer.schemas.api import OllamaModelsResponse
from security_analyzer.utils.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["ollama"])


@router.get("/ollama/models", response_model=OllamaModelsResponse)
def list_ollama_models() -> OllamaModelsResponse:
    """Return locally available Ollama models plus the configured default.

    Always responds ``200``: if Ollama cannot be reached, ``models`` is empty and
    ``available`` is ``false`` so the UI can fall back without special-casing 503.
    """

    settings = get_settings()
    default = getattr(settings, "ollama_model", None) or DEFAULT_MODEL
    host = getattr(settings, "ollama_host", None) or DEFAULT_HOST

    try:
        models = list_models(host=host)
    except OllamaUnavailableError as exc:
        logger.warning("Could not list Ollama models: %s", exc)
        return OllamaModelsResponse(models=[], default=default, available=False)

    return OllamaModelsResponse(models=models, default=default, available=True)
