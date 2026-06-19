"""Parsers for the log formats supported in Milestone 1.

Three tiers, mirroring the blueprint:
- RFC 5424 syslog via ``syslog-rfc5424-parser`` (with a BSD/RFC 3164 regex fallback).
- JSON / JSON-lines via the stdlib ``json`` module.
- Authentication logs via a purpose-built regex extracting user, source IP and
  success/failure.

Each parser returns one or more :class:`ParsedRecord` objects. A record carries
the original ``raw_text`` alongside the structured fields, so the pipeline can
persist both a ``RawLog`` and a ``ParsedLog``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, Iterator, Optional

from security_analyzer.models import LogType

# --- RFC 5424 parser (optional import so the module loads without the dep) ---
try:
    from syslog_rfc5424_parser import ParseError, SyslogMessage  # type: ignore

    _HAS_RFC5424 = True
except Exception:  # pragma: no cover - dependency optional at import time
    _HAS_RFC5424 = False

    class ParseError(Exception):  # type: ignore
        ...

    SyslogMessage = None  # type: ignore


@dataclass
class ParsedRecord:
    """Intermediate parse result, prior to model construction."""

    raw_text: str
    timestamp: Optional[datetime] = None
    hostname: Optional[str] = None
    facility: Optional[str] = None
    severity: Optional[str] = None
    message_body: dict[str, Any] = field(default_factory=dict)


_BSD_SYSLOG_RE = re.compile(
    r"^(?P<month>[A-Z][a-z]{2})\s+(?P<day>\d{1,2})\s+"
    r"(?P<time>\d{2}:\d{2}:\d{2})\s+(?P<host>\S+)\s+"
    r"(?P<tag>[^:\[\s]+)(?:\[(?P<pid>\d+)\])?:\s*(?P<message>.*)$"
)

_IPV4_RE = re.compile(r"\b(?P<ip>(?:\d{1,3}\.){3}\d{1,3})\b")

_AUTH_PATTERNS = [
    (
        re.compile(
            r"Failed password for (?:invalid user )?(?P<user>\S+) from (?P<ip>\S+)"
        ),
        "failure",
    ),
    (
        re.compile(r"Accepted password for (?P<user>\S+) from (?P<ip>\S+)"),
        "success",
    ),
    (
        re.compile(r"Accepted publickey for (?P<user>\S+) from (?P<ip>\S+)"),
        "success",
    ),
    (
        re.compile(r"authentication failure;.*?user=(?P<user>\S+)"),
        "failure",
    ),
    (
        re.compile(r"Invalid user (?P<user>\S+) from (?P<ip>\S+)"),
        "failure",
    ),
]

_MONTHS = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}


def _parse_bsd_timestamp(month: str, day: str, time_str: str) -> Optional[datetime]:
    try:
        hour, minute, second = (int(part) for part in time_str.split(":"))
        return datetime(
            year=datetime.now().year,
            month=_MONTHS[month],
            day=int(day),
            hour=hour,
            minute=minute,
            second=second,
        )
    except (ValueError, KeyError):
        return None


def _parse_bsd_syslog(line: str) -> Optional[ParsedRecord]:
    match = _BSD_SYSLOG_RE.match(line)
    if not match:
        return None
    body: dict[str, Any] = {"tag": match.group("tag"), "message": match.group("message")}
    if match.group("pid"):
        body["pid"] = match.group("pid")
    return ParsedRecord(
        raw_text=line,
        timestamp=_parse_bsd_timestamp(
            match.group("month"), match.group("day"), match.group("time")
        ),
        hostname=match.group("host"),
        message_body=body,
    )


def parse_syslog_line(line: str) -> ParsedRecord:
    """Parse a single syslog line (RFC 5424 first, BSD fallback, raw last)."""

    line = line.rstrip("\n")
    if _HAS_RFC5424:
        try:
            msg = SyslogMessage.parse(line)
            data = msg.as_dict()
            timestamp = None
            ts_raw = data.get("timestamp")
            if ts_raw:
                try:
                    timestamp = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
                except ValueError:
                    timestamp = None
            return ParsedRecord(
                raw_text=line,
                timestamp=timestamp,
                hostname=data.get("hostname"),
                facility=str(data.get("facility")) if data.get("facility") is not None else None,
                severity=str(data.get("severity")) if data.get("severity") is not None else None,
                message_body={
                    "appname": data.get("appname"),
                    "procid": data.get("procid"),
                    "msgid": data.get("msgid"),
                    "msg": data.get("msg"),
                },
            )
        except ParseError:
            pass

    bsd = _parse_bsd_syslog(line)
    if bsd is not None:
        return bsd

    return ParsedRecord(raw_text=line, message_body={"message": line})


def parse_auth_line(line: str) -> ParsedRecord:
    """Parse an authentication log line, extracting user, IP and event type."""

    line = line.rstrip("\n")
    record = _parse_bsd_syslog(line) or ParsedRecord(
        raw_text=line, message_body={"message": line}
    )
    record.raw_text = line

    message = str(record.message_body.get("message", line))
    event_type: Optional[str] = None
    user: Optional[str] = None
    ip: Optional[str] = None

    for pattern, outcome in _AUTH_PATTERNS:
        match = pattern.search(message)
        if match:
            event_type = outcome
            user = match.groupdict().get("user")
            ip = match.groupdict().get("ip")
            break

    if ip is None:
        ip_match = _IPV4_RE.search(message)
        if ip_match:
            ip = ip_match.group("ip")

    record.message_body.update(
        {
            "event_type": event_type,
            "username": user,
            "ip_address": ip,
        }
    )
    return record


def parse_json_line(line: str) -> Optional[ParsedRecord]:
    """Parse a single JSON object line. Returns ``None`` for blank/invalid lines."""

    line = line.strip()
    if not line:
        return None
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return ParsedRecord(raw_text=line, message_body={"message": line})

    if not isinstance(obj, dict):
        return ParsedRecord(raw_text=line, message_body={"value": obj})

    timestamp = None
    for key in ("timestamp", "time", "@timestamp", "ts", "datetime"):
        if key in obj:
            timestamp = _coerce_datetime(obj[key])
            if timestamp:
                break

    hostname = obj.get("hostname") or obj.get("host")
    severity = obj.get("severity") or obj.get("level") or obj.get("loglevel")

    return ParsedRecord(
        raw_text=line,
        timestamp=timestamp,
        hostname=str(hostname) if hostname is not None else None,
        severity=str(severity) if severity is not None else None,
        message_body=obj,
    )


def _coerce_datetime(value: Any) -> Optional[datetime]:
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value))
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def parse_lines(lines: Iterable[str], log_type: LogType) -> Iterator[ParsedRecord]:
    """Parse an iterable of raw lines according to ``log_type``."""

    for line in lines:
        if not line.strip():
            continue
        if log_type == LogType.JSON:
            record = parse_json_line(line)
            if record is not None:
                yield record
        elif log_type == LogType.AUTH:
            yield parse_auth_line(line)
        else:  # syslog / unknown
            yield parse_syslog_line(line)
