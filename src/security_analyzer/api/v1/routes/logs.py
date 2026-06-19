"""Query endpoint for normalized logs stored in DuckDB."""

from __future__ import annotations

import json

from fastapi import APIRouter, Query

from security_analyzer.database import get_connection
from security_analyzer.schemas import ParsedLogResponse

router = APIRouter(tags=["logs"])


@router.get("/logs", response_model=list[ParsedLogResponse])
def list_logs(
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> list[ParsedLogResponse]:
    """Return normalized log rows from the ``parsed_logs`` table."""

    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT id, raw_log_id, timestamp, hostname, facility, severity, message_body
            FROM parsed_logs
            ORDER BY id
            LIMIT ? OFFSET ?
            """,
            [limit, offset],
        ).fetchall()
    finally:
        conn.close()

    results: list[ParsedLogResponse] = []
    for row in rows:
        message_body = row[6]
        if isinstance(message_body, str):
            try:
                message_body = json.loads(message_body)
            except json.JSONDecodeError:
                message_body = {"raw": message_body}
        results.append(
            ParsedLogResponse(
                id=row[0],
                raw_log_id=row[1],
                timestamp=row[2],
                hostname=row[3],
                facility=row[4],
                severity=row[5],
                message_body=message_body or {},
            )
        )
    return results
