"""DuckDB initialization and connection management.

DuckDB is an in-process analytical database: the entire dataset lives in a single
file, which fits the offline-first requirement perfectly.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from security_analyzer.config import Settings, get_settings
from security_analyzer.utils.logging_config import get_logger

logger = get_logger(__name__)

# Sequences + tables for Milestone 1 (raw_logs, parsed_logs). The anomaly,
# cluster and incident tables are created too so later milestones can write to
# them immediately.
_SCHEMA_STATEMENTS = [
    "CREATE SEQUENCE IF NOT EXISTS raw_logs_id_seq START 1",
    "CREATE SEQUENCE IF NOT EXISTS parsed_logs_id_seq START 1",
    "CREATE SEQUENCE IF NOT EXISTS anomalies_id_seq START 1",
    "CREATE SEQUENCE IF NOT EXISTS clusters_id_seq START 1",
    "CREATE SEQUENCE IF NOT EXISTS incidents_id_seq START 1",
    """
    CREATE TABLE IF NOT EXISTS raw_logs (
        id BIGINT PRIMARY KEY DEFAULT nextval('raw_logs_id_seq'),
        source_path VARCHAR NOT NULL,
        raw_text VARCHAR NOT NULL,
        timestamp TIMESTAMP,
        log_type VARCHAR NOT NULL DEFAULT 'unknown'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS parsed_logs (
        id BIGINT PRIMARY KEY DEFAULT nextval('parsed_logs_id_seq'),
        raw_log_id BIGINT NOT NULL,
        timestamp TIMESTAMP,
        hostname VARCHAR,
        facility VARCHAR,
        severity VARCHAR,
        message_body JSON
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS anomalies (
        id BIGINT PRIMARY KEY DEFAULT nextval('anomalies_id_seq'),
        parsed_log_id BIGINT NOT NULL,
        anomaly_score DOUBLE NOT NULL,
        is_anomaly BOOLEAN NOT NULL DEFAULT FALSE,
        detected_at TIMESTAMP DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS clusters (
        id BIGINT PRIMARY KEY DEFAULT nextval('clusters_id_seq'),
        cluster_label INTEGER NOT NULL,
        description VARCHAR
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS incidents (
        id BIGINT PRIMARY KEY DEFAULT nextval('incidents_id_seq'),
        cluster_id BIGINT NOT NULL,
        summary VARCHAR,
        attack_chain_timeline JSON,
        remediation_steps JSON,
        llm_analysis_metadata JSON
    )
    """,
    # Milestone 3: associate each anomaly with the cluster it belongs to.
    # Idempotent + backward compatible so existing databases upgrade in place.
    "ALTER TABLE anomalies ADD COLUMN IF NOT EXISTS cluster_id BIGINT",
    # Hybrid analysis: store the structured/prioritized incident fields additively
    # so pre-existing rows/databases upgrade in place without a migration.
    "ALTER TABLE incidents ADD COLUMN IF NOT EXISTS title VARCHAR",
    "ALTER TABLE incidents ADD COLUMN IF NOT EXISTS severity VARCHAR",
    "ALTER TABLE incidents ADD COLUMN IF NOT EXISTS confidence DOUBLE",
    "ALTER TABLE incidents ADD COLUMN IF NOT EXISTS attack_type VARCHAR",
    "ALTER TABLE incidents ADD COLUMN IF NOT EXISTS indicators JSON",
    "ALTER TABLE incidents ADD COLUMN IF NOT EXISTS mitre_attack JSON",
    "ALTER TABLE incidents ADD COLUMN IF NOT EXISTS attack_chain JSON",
    "ALTER TABLE incidents ADD COLUMN IF NOT EXISTS remediation JSON",
    "ALTER TABLE incidents ADD COLUMN IF NOT EXISTS affected_assets JSON",
    "ALTER TABLE incidents ADD COLUMN IF NOT EXISTS false_positive JSON",
]


def get_connection(settings: Settings | None = None) -> duckdb.DuckDBPyConnection:
    """Open (or create) the DuckDB database file and return a connection."""

    settings = settings or get_settings()
    db_path: Path = settings.database_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path))


def init_db(settings: Settings | None = None) -> None:
    """Create the schema if it does not already exist."""

    settings = settings or get_settings()
    conn = get_connection(settings)
    try:
        for statement in _SCHEMA_STATEMENTS:
            conn.execute(statement)
        logger.info("DuckDB schema initialized at %s", settings.database_path)
    finally:
        conn.close()
