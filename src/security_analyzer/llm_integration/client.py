"""Ollama client scaffolding (Milestone 4 - not yet implemented)."""

from __future__ import annotations

from security_analyzer.utils.hardware import DeviceInfo, detect_device, ollama_use_gpu


class OllamaClient:
    """Placeholder for the structured-output Ollama integration."""

    def __init__(self, model: str = "phi3", device: DeviceInfo | None = None) -> None:
        self.model = model
        self.device = device or detect_device()
        self.use_gpu = ollama_use_gpu(self.device)

    def summarize_incident(self, prompt: str, schema: dict) -> dict:  # pragma: no cover
        raise NotImplementedError(
            "Milestone 4: structured LLM summarization not yet implemented."
        )
