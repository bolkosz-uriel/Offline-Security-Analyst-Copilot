"""Hardware-aware compute detection (CPU / GPU).

The application adapts to whatever machine it runs on. ``device="auto"`` resolves
to a GPU execution path when one is available, otherwise CPU. Users can force a
specific device via the ``SA_DEVICE`` setting for reproducibility or to honor the
strict offline constraint.

Milestone 1 only exercises *detection* and ``/health`` reporting; the resolved
providers are consumed by ONNX Runtime (Milestones 2/4) and the Ollama
integration (Milestone 4).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from security_analyzer.config import DevicePreference, Settings, get_settings

# ONNX execution providers, in priority order, that count as "GPU".
_GPU_PROVIDERS = (
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "ROCMExecutionProvider",
    "MIGraphXExecutionProvider",
)
_CPU_PROVIDER = "CPUExecutionProvider"


@dataclass
class DeviceInfo:
    """Resolved compute configuration for the running process."""

    preference: DevicePreference
    resolved: str  # "gpu" or "cpu"
    onnx_providers: list[str] = field(default_factory=list)
    available_onnx_providers: list[str] = field(default_factory=list)
    gpu_available: bool = False
    detail: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "preference": self.preference.value,
            "resolved": self.resolved,
            "gpu_available": self.gpu_available,
            "onnx_providers": self.onnx_providers,
            "available_onnx_providers": self.available_onnx_providers,
            "detail": self.detail,
        }


def _available_onnx_providers() -> list[str]:
    """Return ONNX Runtime providers, or an empty list if ORT is not installed."""

    try:
        import onnxruntime as ort  # type: ignore
    except Exception:  # pragma: no cover - ORT optional at import time
        return []
    try:
        return list(ort.get_available_providers())
    except Exception:  # pragma: no cover - defensive
        return []


def detect_device(settings: Settings | None = None) -> DeviceInfo:
    """Resolve the compute device based on settings and available hardware.

    Resolution rules:
    - ``cpu`` -> always CPU, ONNX uses only ``CPUExecutionProvider``.
    - ``gpu`` -> request GPU providers (with CPU fallback appended); flagged as
      GPU even if ORT cannot confirm, so the user's explicit choice is honored.
    - ``auto`` -> GPU when a GPU provider is available, else CPU.
    """

    settings = settings or get_settings()
    pref = settings.device
    available = _available_onnx_providers()
    gpu_providers_present = [p for p in available if p in _GPU_PROVIDERS]
    gpu_available = bool(gpu_providers_present)

    if pref == DevicePreference.CPU:
        resolved = "cpu"
        providers = [_CPU_PROVIDER]
        detail = "Forced CPU via configuration."
    elif pref == DevicePreference.GPU:
        resolved = "gpu"
        providers = (gpu_providers_present or list(_GPU_PROVIDERS)) + [_CPU_PROVIDER]
        detail = (
            "Forced GPU via configuration."
            if gpu_available
            else "GPU requested but no GPU ONNX provider detected; will fall back to CPU at runtime."
        )
    else:  # AUTO
        if gpu_available:
            resolved = "gpu"
            providers = gpu_providers_present + [_CPU_PROVIDER]
            detail = "Auto-detected GPU execution provider."
        else:
            resolved = "cpu"
            providers = [_CPU_PROVIDER]
            detail = "No GPU detected; using CPU."

    if not available:
        detail += " (onnxruntime not installed; detection limited.)"

    return DeviceInfo(
        preference=pref,
        resolved=resolved,
        onnx_providers=providers,
        available_onnx_providers=available,
        gpu_available=gpu_available,
        detail=detail,
    )


def ollama_use_gpu(device: DeviceInfo) -> bool:
    """Whether the Ollama integration should prefer GPU (Milestone 4).

    Ollama auto-uses a GPU when present; returning ``False`` signals the
    integration to force CPU (e.g. by setting ``CUDA_VISIBLE_DEVICES=""``).
    """

    return device.resolved == "gpu"
