"""Feature engineering for anomaly detection (Milestone 2).

Aggregates the normalized ``parsed_logs`` table into a numeric feature matrix,
one row per ``(hostname, hour)`` window. The aggregation runs entirely inside
DuckDB so it scales with the analytical store and stays offline-first.

The resulting features feed the Isolation Forest model (training in ``train`` and
inference in ``detector``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from security_analyzer.config import Settings, get_settings
from security_analyzer.database import get_connection, init_db
from security_analyzer.utils.logging_config import get_logger

logger = get_logger(__name__)

# Order matters: this is the canonical feature ordering used everywhere
# (training, ONNX export, inference, and the API contract).
FEATURE_COLUMNS: list[str] = [
    "total_events",
    "failed_auth_count",
    "success_auth_count",
    "distinct_source_ips",
    "error_count",
    "warning_count",
]

# DuckDB SQL building the per-(hostname, hour) feature windows. JSON fields are
# extracted from ``message_body``; severity matching is intentionally lenient so
# it covers JSON levels ("ERROR"/"WARNING"), syslog keywords, and numeric
# RFC 5424 severities.
_FEATURE_SQL = """
WITH base AS (
    SELECT
        COALESCE(hostname, 'unknown') AS hostname,
        date_trunc('hour', timestamp) AS window_start,
        lower(COALESCE(severity, '')) AS sev,
        lower(COALESCE(json_extract_string(message_body, '$.event_type'), '')) AS event_type,
        json_extract_string(message_body, '$.ip_address') AS ip_address
    FROM parsed_logs
)
SELECT
    hostname,
    window_start,
    COUNT(*) AS total_events,
    COUNT(*) FILTER (WHERE event_type = 'failure') AS failed_auth_count,
    COUNT(*) FILTER (WHERE event_type = 'success') AS success_auth_count,
    COUNT(DISTINCT ip_address) AS distinct_source_ips,
    COUNT(*) FILTER (
        WHERE sev LIKE '%err%'
           OR sev LIKE '%crit%'
           OR sev LIKE '%alert%'
           OR sev LIKE '%emerg%'
           OR sev IN ('0', '1', '2', '3')
    ) AS error_count,
    COUNT(*) FILTER (
        WHERE sev LIKE '%warn%'
           OR sev = '4'
    ) AS warning_count
FROM base
GROUP BY hostname, window_start
ORDER BY hostname, window_start
"""


@dataclass
class FeatureTable:
    """Engineered features for anomaly detection.

    ``frame`` keeps the human-readable context columns (hostname/window) next to
    the numeric features, while ``matrix`` and ``columns`` are the model-ready
    inputs.
    """

    frame: pl.DataFrame
    matrix: np.ndarray
    columns: list[str]

    @property
    def is_empty(self) -> bool:
        return self.matrix.shape[0] == 0


def build_feature_table(settings: Settings | None = None) -> FeatureTable:
    """Build the feature table from ``parsed_logs`` in DuckDB.

    Returns an empty (but well-formed) :class:`FeatureTable` when there is no
    ingested data, so callers never have to special-case a missing table.
    """

    settings = settings or get_settings()
    init_db(settings)

    conn = get_connection(settings)
    try:
        cursor = conn.execute(_FEATURE_SQL)
        column_names = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
    finally:
        conn.close()

    # Build the frame from plain Python rows so we don't depend on pyarrow
    # (DuckDB's ``.pl()``/``.df()`` helpers require it).
    data = {name: [row[i] for row in rows] for i, name in enumerate(column_names)}
    frame = pl.DataFrame(data)

    if frame.height == 0:
        logger.info("No log data available; returning empty feature table.")
        empty = np.empty((0, len(FEATURE_COLUMNS)), dtype=np.float32)
        return FeatureTable(frame=frame, matrix=empty, columns=list(FEATURE_COLUMNS))

    matrix = (
        frame.select(FEATURE_COLUMNS)
        .to_numpy()
        .astype(np.float32)
    )
    logger.info(
        "Built feature table: %d window(s) x %d feature(s).",
        matrix.shape[0],
        matrix.shape[1],
    )
    return FeatureTable(frame=frame, matrix=matrix, columns=list(FEATURE_COLUMNS))


def vector_from_mapping(values: dict[str, float]) -> np.ndarray:
    """Build a single ordered feature vector from a name->value mapping.

    Missing features default to ``0.0`` so partial inputs still work.
    """

    row = [float(values.get(name, 0.0)) for name in FEATURE_COLUMNS]
    return np.asarray([row], dtype=np.float32)
