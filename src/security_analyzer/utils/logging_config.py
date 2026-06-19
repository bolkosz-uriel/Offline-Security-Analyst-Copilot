"""Structured JSON logging configuration.

Produces machine-readable key-value logs to improve observability, as recommended
in the blueprint.
"""

from __future__ import annotations

import logging

try:  # python-json-logger >= 3.1 moved the formatter to pythonjsonlogger.json
    from pythonjsonlogger.json import JsonFormatter
except ImportError:  # pragma: no cover - older versions
    from pythonjsonlogger.jsonlogger import JsonFormatter

_CONFIGURED = False


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging with a JSON formatter (idempotent)."""

    global _CONFIGURED
    if _CONFIGURED:
        return

    handler = logging.StreamHandler()
    formatter = JsonFormatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger for ``name``."""

    configure_logging()
    return logging.getLogger(name)
