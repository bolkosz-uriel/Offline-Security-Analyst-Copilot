"""Integration test for the ingestion pipeline against a temp DuckDB."""

from pathlib import Path

from security_analyzer.config import Settings
from security_analyzer.database import get_connection
from security_analyzer.ingestion.pipeline import ingest_directory


def _make_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "auth.log").write_text(
        "Jun 18 09:02:33 web01 sshd[4412]: Failed password for bob from 203.0.113.7 port 51044 ssh2\n",
        encoding="utf-8",
    )
    (data_dir / "app.jsonl").write_text(
        '{"timestamp": "2026-06-18T09:10:00Z", "level": "INFO", "hostname": "api01", "message": "ok"}\n',
        encoding="utf-8",
    )
    return Settings(
        database_path=tmp_path / "test.duckdb",
        log_dir=data_dir,
    )


def test_ingest_directory_populates_duckdb(tmp_path):
    settings = _make_settings(tmp_path)

    result = ingest_directory(settings.log_dir, settings=settings)

    assert result.files_scanned == 2
    assert result.records_ingested == 2

    conn = get_connection(settings)
    try:
        raw_count = conn.execute("SELECT COUNT(*) FROM raw_logs").fetchone()[0]
        parsed_count = conn.execute("SELECT COUNT(*) FROM parsed_logs").fetchone()[0]
    finally:
        conn.close()

    assert raw_count == 2
    assert parsed_count == 2
