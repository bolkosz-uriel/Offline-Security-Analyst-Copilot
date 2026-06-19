"""Recursive log file discovery and type classification.

Walks a directory tree, finds candidate log files, and classifies each one as
syslog, auth, or JSON using lightweight filename + content heuristics. The
classification picks the parser used downstream; parsers themselves are tolerant,
so a misclassification degrades gracefully rather than failing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from security_analyzer.models import LogType

# File extensions we treat as text logs. Extensionless files (common for syslog)
# are also considered.
_LOG_SUFFIXES = {".log", ".json", ".jsonl", ".ndjson", ".txt", ".syslog", ""}

# Files we never want to ingest even if they slip into a log directory.
_IGNORED_SUFFIXES = {".duckdb", ".wal", ".pkl", ".onnx", ".pdf", ".gz", ".zip"}


@dataclass
class DiscoveredFile:
    """A candidate log file plus its detected type."""

    path: Path
    log_type: LogType


def _looks_like_json(sample: str) -> bool:
    stripped = sample.lstrip()
    return stripped.startswith("{") or stripped.startswith("[")


def _looks_like_auth(name: str, sample: str) -> bool:
    lower_name = name.lower()
    if "auth" in lower_name or "secure" in lower_name:
        return True
    markers = ("sshd", "sudo", "authentication failure", "Failed password", "Accepted password")
    return any(marker in sample for marker in markers)


def classify_content(path: Path, sample: str) -> LogType:
    """Classify a single file from its name and a content sample."""

    name = path.name
    if _looks_like_json(sample) or path.suffix.lower() in {".json", ".jsonl", ".ndjson"}:
        return LogType.JSON
    if _looks_like_auth(name, sample):
        return LogType.AUTH
    if sample.strip():
        # Default text logs to syslog; the syslog parser falls back gracefully.
        return LogType.SYSLOG
    return LogType.UNKNOWN


def _read_sample(path: Path, max_bytes: int = 4096) -> str:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            return handle.read(max_bytes)
    except OSError:
        return ""


def classify_file(path: Path) -> LogType:
    """Classify a file on disk."""

    return classify_content(path, _read_sample(path))


def scan_directory(directory: Path) -> list[DiscoveredFile]:
    """Recursively scan ``directory`` and return classified log files."""

    directory = Path(directory)
    discovered: list[DiscoveredFile] = []
    if not directory.exists():
        return discovered

    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in _IGNORED_SUFFIXES:
            continue
        if suffix not in _LOG_SUFFIXES:
            continue
        log_type = classify_file(path)
        if log_type == LogType.UNKNOWN:
            continue
        discovered.append(DiscoveredFile(path=path, log_type=log_type))

    return discovered
