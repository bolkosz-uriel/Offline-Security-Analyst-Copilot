"""Map parser output onto the standardized core models.

A :class:`ParsedRecord` from the parsers is split into a :class:`RawLog` (the
original text) and a :class:`ParsedLog` (the structured fields). The pipeline
persists the RawLog first, then links the ParsedLog via ``raw_log_id``.
"""

from __future__ import annotations

from security_analyzer.ingestion.parsers import ParsedRecord
from security_analyzer.models import LogType, ParsedLog, RawLog


def normalize_record(
    record: ParsedRecord, source_path: str, log_type: LogType
) -> tuple[RawLog, ParsedLog]:
    """Return a (RawLog, ParsedLog) pair for a parsed record.

    The returned ``ParsedLog`` has ``raw_log_id=-1`` as a placeholder; the
    pipeline assigns the real foreign key after inserting the RawLog.
    """

    raw_log = RawLog(
        source_path=source_path,
        raw_text=record.raw_text,
        timestamp=record.timestamp,
        log_type=log_type,
    )

    # Drop empty values so message_body stays compact and queryable.
    message_body = {k: v for k, v in record.message_body.items() if v is not None}

    parsed_log = ParsedLog(
        raw_log_id=-1,
        timestamp=record.timestamp,
        hostname=record.hostname,
        facility=record.facility,
        severity=record.severity,
        message_body=message_body,
    )

    return raw_log, parsed_log
