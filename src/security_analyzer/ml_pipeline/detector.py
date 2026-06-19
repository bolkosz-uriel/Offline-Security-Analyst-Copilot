"""Anomaly detection scaffolding (Milestone 2 - not yet implemented).

The detector will load an ONNX model and create an ``InferenceSession`` using the
execution providers resolved from the configured/detected device, so it runs on
GPU when available and falls back to CPU otherwise.
"""

from __future__ import annotations

from security_analyzer.utils.hardware import DeviceInfo, detect_device


def resolve_onnx_providers(device: DeviceInfo | None = None) -> list[str]:
    """Return the ONNX Runtime provider list to use for inference."""

    device = device or detect_device()
    return device.onnx_providers


class IsolationForestDetector:
    """Placeholder for the ONNX-backed Isolation Forest detector."""

    def __init__(self, device: DeviceInfo | None = None) -> None:
        self.device = device or detect_device()
        self.providers = resolve_onnx_providers(self.device)

    def predict(self, features) -> None:  # pragma: no cover - stub
        raise NotImplementedError("Milestone 2: ONNX inference not yet implemented.")
