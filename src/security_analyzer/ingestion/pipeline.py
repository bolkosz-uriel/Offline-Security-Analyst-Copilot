"""Ingestion pipeline: scan -> parse -> normalize -> insert into DuckDB."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from security_analyzer.config import Settings, get_settings
from security_analyzer.database import get_connection, init_db
from security_analyzer.ingestion.parsers import parse_lines
from security_analyzer.ingestion.scanner import scan_directory
from security_analyzer.models import LogType
from security_analyzer.normalization import normalize_record
from security_analyzer.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class IngestionResult:
    """Summary of an ingestion run."""

    files_scanned: int
    records_ingested: int
    by_type: dict[str, int]

    def as_dict(self) -> dict[str, object]:
        return {
            "files_scanned": self.files_scanned,
            "records_ingested": self.records_ingested,
            "by_type": self.by_type,
        }


def ingest_directory(
    directory: Path | str | None = None, settings: Settings | None = None
) -> IngestionResult:
    """Run the full ingestion pipeline over ``directory``."""

    settings = settings or get_settings()
    target = Path(directory) if directory is not None else settings.log_dir

    init_db(settings)
    discovered = scan_directory(target)
    logger.info("Discovered %d log file(s) under %s", len(discovered), target)

    by_type: dict[str, int] = {}
    total = 0
    conn = get_connection(settings)
    try:
        for found in discovered:
            count = _ingest_file(conn, found.path, found.log_type)
            total += count
            by_type[found.log_type.value] = by_type.get(found.log_type.value, 0) + count
        conn.commit()
    finally:
        conn.close()

    logger.info("Ingested %d record(s) across %d file(s)", total, len(discovered))
    return IngestionResult(
        files_scanned=len(discovered), records_ingested=total, by_type=by_type
    )


def _ingest_file(conn, path: Path, log_type: LogType) -> int:
    """Parse and insert a single file. Returns the number of records inserted."""

    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            lines = handle.readlines()
    except OSError as exc:  # pragma: no cover - defensive
        logger.warning("Could not read %s: %s", path, exc)
        return 0

    inserted = 0
    for record in parse_lines(lines, log_type):
        raw_log, parsed_log = normalize_record(record, str(path), log_type)

        raw_id = conn.execute(
            """
            INSERT INTO raw_logs (source_path, raw_text, timestamp, log_type)
            VALUES (?, ?, ?, ?)
            RETURNING id
            """,
            [raw_log.source_path, raw_log.raw_text, raw_log.timestamp, raw_log.log_type.value],
        ).fetchone()[0]

        conn.execute(
            """
            INSERT INTO parsed_logs
                (raw_log_id, timestamp, hostname, facility, severity, message_body)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                raw_id,
                parsed_log.timestamp,
                parsed_log.hostname,
                parsed_log.facility,
                parsed_log.severity,
                json.dumps(parsed_log.message_body),
            ],
        )
        inserted += 1

    logger.debug("Ingested %d record(s) from %s", inserted, path)
    return inserted
