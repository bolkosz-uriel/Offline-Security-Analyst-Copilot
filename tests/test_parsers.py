"""Unit tests for the Milestone 1 parsers."""

from security_analyzer.ingestion.parsers import (
    parse_auth_line,
    parse_json_line,
    parse_syslog_line,
)


def test_parse_syslog_bsd_line():
    line = "Jun 18 08:12:01 web01 systemd[1]: Started Daily apt download activities."
    record = parse_syslog_line(line)
    assert record.hostname == "web01"
    assert record.message_body["tag"] == "systemd"
    assert record.message_body["pid"] == "1"
    assert "Started Daily" in record.message_body["message"]
    assert record.timestamp is not None
    assert record.timestamp.month == 6
    assert record.timestamp.day == 18


def test_parse_auth_failed_password():
    line = "Jun 18 09:02:33 web01 sshd[4412]: Failed password for bob from 203.0.113.7 port 51044 ssh2"
    record = parse_auth_line(line)
    assert record.hostname == "web01"
    assert record.message_body["event_type"] == "failure"
    assert record.message_body["username"] == "bob"
    assert record.message_body["ip_address"] == "203.0.113.7"


def test_parse_auth_accepted_password():
    line = "Jun 18 09:01:12 web01 sshd[4410]: Accepted password for alice from 192.168.1.20 port 53122 ssh2"
    record = parse_auth_line(line)
    assert record.message_body["event_type"] == "success"
    assert record.message_body["username"] == "alice"
    assert record.message_body["ip_address"] == "192.168.1.20"


def test_parse_auth_invalid_user():
    line = "Jun 18 09:02:35 web01 sshd[4412]: Failed password for invalid user admin from 203.0.113.7 port 51046 ssh2"
    record = parse_auth_line(line)
    assert record.message_body["event_type"] == "failure"
    assert record.message_body["username"] == "admin"
    assert record.message_body["ip_address"] == "203.0.113.7"


def test_parse_json_line():
    line = '{"timestamp": "2026-06-18T09:10:09Z", "level": "ERROR", "hostname": "api02", "message": "boom", "status": 500}'
    record = parse_json_line(line)
    assert record is not None
    assert record.hostname == "api02"
    assert record.severity == "ERROR"
    assert record.message_body["status"] == 500
    assert record.timestamp is not None
    assert record.timestamp.year == 2026


def test_parse_json_blank_line_returns_none():
    assert parse_json_line("   ") is None
