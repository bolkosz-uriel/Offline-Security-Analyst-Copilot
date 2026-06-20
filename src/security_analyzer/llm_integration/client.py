"""Structured-output Ollama client (Milestone 4).

Wraps the ``ollama`` python package to turn a cluster's raw log snippets into a
validated :class:`IncidentReportSchema`. We rely on Ollama's *structured outputs*:
the JSON schema derived from the Pydantic model is passed as the ``format``
argument, constraining the model to emit conforming JSON, which we then validate.

Everything here is defensive: the local Ollama runtime is optional and frequently
absent on an analyst's offline machine, so connection failures and malformed or
schema-invalid responses raise typed errors the API layer maps to clean HTTP
responses instead of crashing.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from security_analyzer.llm_integration.schemas import IncidentReportSchema
from security_analyzer.utils.hardware import DeviceInfo, detect_device, ollama_use_gpu
from security_analyzer.utils.logging_config import get_logger

logger = get_logger(__name__)

# Sensible offline-first default: a small SLM that runs comfortably on CPU.
DEFAULT_MODEL = "llama3.2:1b"
DEFAULT_HOST = "http://127.0.0.1:11434"

_SYSTEM_PROMPT = (
    "You are an expert security operations analyst. You are given log evidence "
    "for a cluster of anomalous activity detected on one or more hosts. Analyze "
    "the evidence and produce a structured incident report. Be precise and base "
    "every statement on the provided evidence; do not invent hosts, users, or IP "
    "addresses that are not present. Respond ONLY with JSON matching the requested "
    "schema."
)


class OllamaError(RuntimeError):
    """Base class for Ollama integration failures."""


class OllamaUnavailableError(OllamaError):
    """Raised when the Ollama server cannot be reached (not running / bad host)."""


class OllamaResponseError(OllamaError):
    """Raised when the LLM response cannot be parsed/validated into the schema."""


class OllamaClient:
    """Thin, defensive wrapper around the ``ollama`` python client.

    Parameters
    ----------
    model:
        Ollama model tag to use (e.g. ``llama3.2:1b``, ``phi3:mini``).
    device:
        Resolved compute device; defaults to auto-detection. When it resolves to
        CPU we ask Ollama to keep inference on CPU (``num_gpu=0``).
    host:
        Base URL of the Ollama server.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        device: DeviceInfo | None = None,
        host: str = DEFAULT_HOST,
    ) -> None:
        self.model = model
        self.device = device or detect_device()
        self.use_gpu = ollama_use_gpu(self.device)
        self.host = host

    def _client(self) -> Any:
        """Construct the underlying ``ollama.Client``.

        Imported lazily so the package as a whole imports even if ``ollama`` is
        not installed; a missing package surfaces as :class:`OllamaUnavailableError`.
        """

        try:
            import ollama
        except ImportError as exc:  # pragma: no cover - defensive
            raise OllamaUnavailableError(
                "The 'ollama' python package is not installed. "
                "Install it with `pip install ollama`."
            ) from exc
        return ollama.Client(host=self.host)

    def _options(self) -> dict[str, Any]:
        # Low temperature for determinism/grounding: we want the model to stick
        # to the supplied facts, not get creative. ``num_ctx`` keeps a modest
        # context so small models stay fast on CPU.
        options: dict[str, Any] = {"temperature": 0.15, "num_ctx": 4096}
        # Force CPU when the resolved device is not GPU so the offline,
        # CPU-must-work constraint holds even on mixed hardware.
        if not self.use_gpu:
            options["num_gpu"] = 0
        return options

    def summarize_incident(self, prompt: str) -> IncidentReportSchema:
        """Run the model on ``prompt`` and return a validated incident report.

        Raises
        ------
        OllamaUnavailableError
            If the Ollama server/package is unreachable.
        OllamaResponseError
            If the model's response is not valid JSON for the schema.
        """

        client = self._client()
        schema = IncidentReportSchema.model_json_schema()

        try:
            response = client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                format=schema,
                options=self._options(),
            )
        except Exception as exc:  # ollama raises ConnectionError / ResponseError
            # Re-raise schema-validation problems untouched; everything else
            # (connection refused, model-not-found, timeouts) is "unavailable".
            raise OllamaUnavailableError(
                f"Could not reach Ollama at {self.host} using model "
                f"'{self.model}': {exc}"
            ) from exc

        content = _extract_content(response)
        try:
            return IncidentReportSchema.model_validate_json(content)
        except ValidationError as exc:
            logger.warning("LLM returned schema-invalid JSON: %s", exc)
            raise OllamaResponseError(
                f"LLM response did not match IncidentReportSchema: {exc}"
            ) from exc


def list_models(host: str = DEFAULT_HOST) -> list[str]:
    """Return the tags of locally available Ollama models, sorted.

    Raises :class:`OllamaUnavailableError` when the server/package is unreachable,
    mirroring :meth:`OllamaClient.summarize_incident`'s failure mode.
    """

    try:
        import ollama
    except ImportError as exc:  # pragma: no cover - defensive
        raise OllamaUnavailableError(
            "The 'ollama' python package is not installed. "
            "Install it with `pip install ollama`."
        ) from exc

    try:
        response = ollama.Client(host=host).list()
    except Exception as exc:
        raise OllamaUnavailableError(
            f"Could not reach Ollama at {host} to list models: {exc}"
        ) from exc

    return sorted(_extract_model_names(response))


def _extract_model_names(response: Any) -> list[str]:
    """Pull model tags out of an ollama ``list()`` response (object or dict)."""

    models = getattr(response, "models", None)
    if models is None and isinstance(response, dict):
        models = response.get("models", [])
    names: list[str] = []
    for entry in models or []:
        name = getattr(entry, "model", None) or getattr(entry, "name", None)
        if name is None and isinstance(entry, dict):
            name = entry.get("model") or entry.get("name")
        if name:
            names.append(str(name))
    return names


def _extract_content(response: Any) -> str:
    """Pull the message text out of an ollama chat response.

    The ``ollama`` client returns a pydantic-like object in recent versions and a
    plain dict in older ones; support both plus a raw string for easy mocking.
    """

    if isinstance(response, str):
        return response
    message = getattr(response, "message", None)
    if message is not None:
        content = getattr(message, "content", None)
        if content is not None:
            return content
    if isinstance(response, dict):
        msg = response.get("message", {})
        if isinstance(msg, dict) and "content" in msg:
            return msg["content"]
    raise OllamaResponseError(
        "Unexpected Ollama response shape; could not find message content."
    )
