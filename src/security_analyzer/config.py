"""Application settings, separated from core code.

Settings are read from environment variables (prefixed ``SA_``) or an optional
``.env`` file, with sensible offline-first defaults.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DevicePreference(str, Enum):
    """Requested compute device. ``AUTO`` lets the app detect hardware."""

    AUTO = "auto"
    CPU = "cpu"
    GPU = "gpu"


class Settings(BaseSettings):
    """Runtime configuration for the security analyzer."""

    model_config = SettingsConfigDict(
        env_prefix="SA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Offline Security Analyst Copilot"

    # Where the DuckDB analytical database lives (single-file, offline-first).
    database_path: Path = Field(default=PROJECT_ROOT / "security_analyzer.duckdb")

    # Default directory scanned by the ingestion pipeline.
    log_dir: Path = Field(default=PROJECT_ROOT / "data")

    # Output directory for generated PDF reports (Milestone 5).
    reports_dir: Path = Field(default=PROJECT_ROOT / "reports")

    # Directory holding trained ML artifacts (Milestones 2/4).
    models_dir: Path = Field(default=PROJECT_ROOT / "models")

    # Compute preference. "auto" resolves to GPU when available, else CPU.
    device: DevicePreference = Field(default=DevicePreference.AUTO)

    # Local LLM (Ollama) settings (Milestone 4). Defaults target a small SLM that
    # runs comfortably on CPU; override via SA_OLLAMA_MODEL / SA_OLLAMA_HOST.
    ollama_model: str = Field(default="llama3.2:1b")
    ollama_host: str = Field(default="http://127.0.0.1:11434")


def get_settings() -> Settings:
    """Return application settings (instantiated fresh; cheap and override-friendly)."""

    return Settings()
