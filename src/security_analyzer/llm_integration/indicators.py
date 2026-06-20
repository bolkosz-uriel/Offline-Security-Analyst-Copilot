"""Deterministic IOC & signal extraction and rule-based classification.

This is the *model-independent* half of the hybrid incident analysis: it computes
hard facts straight from the database and derives an attack-type classification,
a MITRE ATT&CK baseline, and value-filled remediation seeds. These outputs are
both (1) returned by the API so the UI can render an Indicators / IOCs panel and
(2) injected into the LLM prompt as grounding facts so even a 1B model produces a
specific, actionable report (or, if the model is weak, so the deterministic
fallbacks still are).

Everything here is best-effort and never raises on missing/odd data: absent
fields yield empty lists, and any DB hiccup degrades to an empty-but-well-formed
indicators dict.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timedelta
from typing import Any

from security_analyzer.utils.logging_config import get_logger

logger = get_logger(__name__)

# Attack types we classify into (closed set; mirrors the blueprint).
ATTACK_TYPES = (
    "brute_force",
    "credential_stuffing",
    "port_scan",
    "privilege_escalation",
    "c2_beacon",
    "web_app_attack",
    "data_exfiltration",
    "unknown",
)

# How many top offenders / notable lines to surface.
_TOP_N = 5
_MAX_NOTABLE = 6

_IPV4_RE = re.compile(r"\b(?P<ip>(?:\d{1,3}\.){3}\d{1,3})\b")
_PORT_RE = re.compile(r"\bport\s+(?P<port>\d{1,5})\b", re.IGNORECASE)
_USER_RE = re.compile(r"\buser[=\s]+(?P<user>[\w.$-]+)", re.IGNORECASE)

# Markers used to flag notable lines and derive classification signals.
_PRIV_MARKERS = re.compile(
    r"(uid=0|to root|new user|useradd|adduser|sudo|COMMAND=|"
    r"privilege|gid=0|usermod -aG sudo|to=root)",
    re.IGNORECASE,
)
_WEB_ATTACK_MARKERS = re.compile(
    r"(union\s+select|select.+from|or\s+1=1|\.\./|%2e%2e|<script|"
    r"/etc/passwd|cmd=|wget\s|curl\s|sqlmap|nikto|/wp-admin|/admin)",
    re.IGNORECASE,
)
_EXFIL_MARKERS = re.compile(
    r"(exfil|data transfer|bytes_sent|bytes sent|uploaded|outbound transfer|"
    r"large response|scp |rsync |tar czf|\.zip\b|\.tar\b)",
    re.IGNORECASE,
)
_PRIV_USERS = {"root", "admin", "administrator", "superuser", "sa"}


def _empty_indicators() -> dict[str, Any]:
    return {
        "source_ips": [],
        "target_users": [],
        "hosts": [],
        "ports": [],
        "time_window": {"start": None, "end": None},
        "counts": {
            "total_events": 0,
            "failed_auth": 0,
            "success_auth": 0,
            "distinct_source_ips": 0,
            "error_count": 0,
            "warning_count": 0,
        },
        "notable_events": [],
        "signals": {
            "privilege_escalation": False,
            "web_app_attack": False,
            "data_exfiltration": False,
            "success_after_failure": False,
            "distinct_ports": 0,
            "max_ports_per_ip": 0,
        },
    }


def _as_dict(message_body: Any) -> dict[str, Any]:
    if isinstance(message_body, dict):
        return message_body
    if isinstance(message_body, str):
        try:
            parsed = json.loads(message_body)
            return parsed if isinstance(parsed, dict) else {}
        except (TypeError, ValueError):
            return {}
    return {}


def _parse_ts(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _window_bounds(members: list[dict[str, Any]]) -> tuple[datetime | None, datetime | None]:
    """Min/max member timestamps; members carry hour-truncated window starts."""

    stamps = [
        ts for ts in (_parse_ts(m.get("timestamp")) for m in members) if ts is not None
    ]
    if not stamps:
        return None, None
    # Members are hour windows; extend the end by an hour to cover the window.
    return min(stamps), max(stamps) + timedelta(hours=1)


def _fetch_cluster_rows(
    conn: Any, members: list[dict[str, Any]]
) -> list[tuple[Any, Any, Any, Any, Any]]:
    """Return (timestamp, hostname, severity, message_body, raw_text) rows for
    the cluster's exact (host, hour) windows. Best-effort; never raises."""

    hosts = sorted({m["hostname"] for m in members if m.get("hostname")})
    if not hosts:
        return []

    # Build precise (host, hour) window predicates so we stay cluster-scoped.
    windows: set[tuple[str, datetime]] = set()
    for m in members:
        host = m.get("hostname")
        ts = _parse_ts(m.get("timestamp"))
        if host and ts is not None:
            windows.add((str(host), ts.replace(minute=0, second=0, microsecond=0)))

    try:
        if windows:
            clauses = []
            params: list[Any] = []
            for host, hour in sorted(windows):
                clauses.append(
                    "(p.hostname = ? AND date_trunc('hour', p.timestamp) = ?)"
                )
                params.extend([host, hour])
            where = " OR ".join(clauses)
            sql = (
                "SELECT p.timestamp, p.hostname, p.severity, p.message_body, "
                "r.raw_text FROM parsed_logs p "
                "JOIN raw_logs r ON r.id = p.raw_log_id "
                f"WHERE {where} ORDER BY p.timestamp"
            )
            return conn.execute(sql, params).fetchall()

        placeholders = ", ".join("?" for _ in hosts)
        sql = (
            "SELECT p.timestamp, p.hostname, p.severity, p.message_body, "
            "r.raw_text FROM parsed_logs p "
            "JOIN raw_logs r ON r.id = p.raw_log_id "
            f"WHERE p.hostname IN ({placeholders}) ORDER BY p.timestamp"
        )
        return conn.execute(sql, hosts).fetchall()
    except Exception as exc:  # pragma: no cover - defensive, DB shape can vary
        logger.warning("extract_indicators: row fetch failed: %s", exc)
        return []


def _is_error_sev(sev: str) -> bool:
    return bool(
        re.search(r"err|crit|alert|emerg", sev) or sev in {"0", "1", "2", "3"}
    )


def _is_warn_sev(sev: str) -> bool:
    return "warn" in sev or sev == "4"


def extract_indicators(conn: Any, incident: dict[str, Any]) -> dict[str, Any]:
    """Compute structured IOCs and signals for ONE cluster.

    Parameters
    ----------
    conn:
        An open DuckDB connection.
    incident:
        A cluster dict from :func:`fetch_incidents` (uses ``members`` with
        ``hostname`` and ``timestamp``).

    Returns
    -------
    dict
        The indicators contract (see ``_empty_indicators``). Robust: missing data
        yields empty lists/zeros and never raises.
    """

    result = _empty_indicators()
    members = incident.get("members") or []
    rows = _fetch_cluster_rows(conn, members)

    start, end = _window_bounds(members)
    result["time_window"] = {
        "start": start.isoformat() if start else None,
        "end": end.isoformat() if end else None,
    }
    result["hosts"] = sorted({m["hostname"] for m in members if m.get("hostname")})

    if not rows:
        return result

    ip_counter: Counter[str] = Counter()
    user_counter: Counter[str] = Counter()
    port_counter: Counter[int] = Counter()
    ip_ports: dict[str, set[int]] = {}
    total = failed = success = errors = warnings = 0
    seen_users_priv = False
    web_attack = exfil = priv = success_after_failure = False
    seen_failure = False
    notable: list[str] = []
    seen_notable: set[str] = set()

    for ts, _host, severity, message_body, raw_text in rows:
        total += 1
        body = _as_dict(message_body)
        text = str(raw_text or "")
        msg = str(body.get("message") or body.get("msg") or text)

        sev = str(severity or body.get("level") or "").strip().lower()
        if _is_error_sev(sev):
            errors += 1
        elif _is_warn_sev(sev):
            warnings += 1

        event_type = str(body.get("event_type") or "").lower()
        if event_type == "failure":
            failed += 1
            seen_failure = True
        elif event_type == "success":
            success += 1
            if seen_failure:
                success_after_failure = True

        # Source IP: structured field first, then regex on the message/raw text.
        ip = body.get("ip_address") or body.get("ip")
        if not ip:
            m = _IPV4_RE.search(text)
            ip = m.group("ip") if m else None
        if ip:
            ip = str(ip)
            ip_counter[ip] += 1
            ip_ports.setdefault(ip, set())

        # Target user: structured field first (username/user), then regex.
        user = body.get("username") or body.get("user")
        if not user:
            m = _USER_RE.search(msg)
            user = m.group("user") if m else None
        if user:
            user = str(user)
            user_counter[user] += 1
            if user.lower() in _PRIV_USERS:
                seen_users_priv = True

        # Ports: best-effort regex from the raw text/message.
        for pm in _PORT_RE.finditer(text or msg):
            try:
                port = int(pm.group("port"))
            except ValueError:
                continue
            if 0 < port <= 65535:
                port_counter[port] += 1
                if ip:
                    ip_ports[ip].add(port)

        # Web status codes (4xx/5xx) hint at web-app attacks/scanning.
        status = body.get("status")
        if isinstance(status, (int, float)) and 400 <= int(status) <= 599:
            errors += 0  # already covered by severity where present
            if _WEB_ATTACK_MARKERS.search(msg) or _WEB_ATTACK_MARKERS.search(text):
                web_attack = True

        if _WEB_ATTACK_MARKERS.search(msg) or _WEB_ATTACK_MARKERS.search(text):
            web_attack = True
        if _EXFIL_MARKERS.search(msg) or _EXFIL_MARKERS.search(text):
            exfil = True
        if _PRIV_MARKERS.search(msg) or _PRIV_MARKERS.search(text):
            priv = True

        # Collect a few notable lines: successes, privilege/web/exfil markers.
        line = text.strip() or msg.strip()
        if line and line not in seen_notable:
            is_notable = (
                event_type == "success"
                or _PRIV_MARKERS.search(line)
                or _WEB_ATTACK_MARKERS.search(line)
                or _EXFIL_MARKERS.search(line)
            )
            if is_notable and len(notable) < _MAX_NOTABLE:
                seen_notable.add(line)
                notable.append(line)

    max_ports_per_ip = max((len(p) for p in ip_ports.values()), default=0)

    result["source_ips"] = [
        {"ip": ip, "count": c} for ip, c in ip_counter.most_common(_TOP_N)
    ]
    result["target_users"] = [
        {"user": u, "count": c} for u, c in user_counter.most_common(_TOP_N)
    ]
    result["ports"] = [
        {"port": p, "count": c} for p, c in port_counter.most_common(_TOP_N)
    ]
    result["counts"] = {
        "total_events": total,
        "failed_auth": failed,
        "success_auth": success,
        "distinct_source_ips": len(ip_counter),
        "error_count": errors,
        "warning_count": warnings,
    }
    result["notable_events"] = notable
    result["signals"] = {
        "privilege_escalation": bool(priv or (seen_users_priv and failed > 0)),
        "web_app_attack": bool(web_attack),
        "data_exfiltration": bool(exfil),
        "success_after_failure": bool(success_after_failure),
        "distinct_ports": len(port_counter),
        "max_ports_per_ip": int(max_ports_per_ip),
    }
    return result


def classify_attack_type(
    indicators: dict[str, Any], features: dict[str, Any] | None = None
) -> str:
    """Heuristically classify the cluster into one of :data:`ATTACK_TYPES`.

    Uses the computed counts/signals (and optional clustering ``features``). The
    cascade is ordered most-specific first so e.g. a privilege-escalation marker
    wins over a generic brute-force count.
    """

    features = features or {}
    counts = indicators.get("counts", {}) or {}
    signals = indicators.get("signals", {}) or {}

    failed = int(counts.get("failed_auth", features.get("failed_auth_count", 0)) or 0)
    success = int(
        counts.get("success_auth", features.get("success_auth_count", 0)) or 0
    )
    distinct_ips = int(
        counts.get("distinct_source_ips", features.get("distinct_source_ips", 0)) or 0
    )
    errors = int(counts.get("error_count", features.get("error_count", 0)) or 0)
    distinct_ports = int(signals.get("distinct_ports", 0) or 0)
    max_ports_per_ip = int(signals.get("max_ports_per_ip", 0) or 0)

    if signals.get("privilege_escalation"):
        return "privilege_escalation"
    if signals.get("data_exfiltration"):
        return "data_exfiltration"
    if signals.get("web_app_attack") or (errors >= 5 and distinct_ports == 0 and failed == 0):
        return "web_app_attack"
    if (distinct_ports >= 15 or max_ports_per_ip >= 15) and failed < 5:
        return "port_scan"
    if failed >= 5:
        return "credential_stuffing" if distinct_ips >= 5 else "brute_force"
    # A lone host talking to a single external IP across many events ~ beacon.
    if distinct_ips == 1 and int(counts.get("total_events", 0)) >= 10 and failed == 0:
        return "c2_beacon"
    return "unknown"


# --------------------------------------------------------------------------- #
# MITRE ATT&CK baseline
# --------------------------------------------------------------------------- #
def _t(technique_id: str, technique_name: str, tactic: str) -> dict[str, str]:
    return {
        "technique_id": technique_id,
        "technique_name": technique_name,
        "tactic": tactic,
    }


ATTACK_TYPE_MITRE: dict[str, list[dict[str, str]]] = {
    "brute_force": [_t("T1110", "Brute Force", "Credential Access")],
    "credential_stuffing": [
        _t("T1110.004", "Credential Stuffing", "Credential Access")
    ],
    "port_scan": [_t("T1046", "Network Service Discovery", "Discovery")],
    "privilege_escalation": [
        _t("T1068", "Exploitation for Privilege Escalation", "Privilege Escalation"),
        _t("T1548", "Abuse Elevation Control Mechanism", "Privilege Escalation"),
    ],
    "c2_beacon": [_t("T1071", "Application Layer Protocol", "Command and Control")],
    "web_app_attack": [
        _t("T1190", "Exploit Public-Facing Application", "Initial Access")
    ],
    "data_exfiltration": [
        _t("T1041", "Exfiltration Over C2 Channel", "Exfiltration")
    ],
    "unknown": [],
}

# A small known-good set so we can drop hallucinated technique ids the LLM emits.
KNOWN_TECHNIQUE_IDS: set[str] = {
    "T1110",
    "T1110.001",
    "T1110.003",
    "T1110.004",
    "T1078",
    "T1046",
    "T1068",
    "T1548",
    "T1071",
    "T1190",
    "T1041",
    "T1059",
    "T1021",
    "T1098",
    "T1136",
    "T1003",
    "T1133",
}

_TECHNIQUE_ID_RE = re.compile(r"^T\d{4}(?:\.\d{3})?$")


def is_valid_technique_id(technique_id: str) -> bool:
    """True for a well-formed ATT&CK technique id (``T####`` or ``T####.###``)."""

    return bool(_TECHNIQUE_ID_RE.match(str(technique_id or "").strip()))


def mitre_baseline(attack_type: str, indicators: dict[str, Any]) -> list[dict[str, str]]:
    """Deterministic MITRE baseline for an attack type.

    Adds *Valid Accounts* (T1078) when a successful auth followed failures, since
    that strongly implies a compromised credential regardless of attack type.
    """

    baseline = [dict(t) for t in ATTACK_TYPE_MITRE.get(attack_type, [])]
    signals = indicators.get("signals", {}) or {}
    if signals.get("success_after_failure") and not any(
        t["technique_id"] == "T1078" for t in baseline
    ):
        baseline.append(_t("T1078", "Valid Accounts", "Defense Evasion"))
    return baseline


# --------------------------------------------------------------------------- #
# Templated remediation seeds
# --------------------------------------------------------------------------- #
def _first_ip(indicators: dict[str, Any]) -> str | None:
    ips = indicators.get("source_ips") or []
    return ips[0]["ip"] if ips else None


def _first_user(indicators: dict[str, Any]) -> str | None:
    users = indicators.get("target_users") or []
    return users[0]["user"] if users else None


def _first_host(indicators: dict[str, Any]) -> str | None:
    hosts = indicators.get("hosts") or []
    return hosts[0] if hosts else None


def remediation_seeds(
    attack_type: str, indicators: dict[str, Any]
) -> dict[str, list[str]]:
    """Value-filled candidate remediation, grouped immediate/investigation/hardening.

    Fills templates with the real IOCs (top IP/user/host) so the seeds are
    directly actionable, and so the LLM refines rather than invents.
    """

    ip = _first_ip(indicators)
    user = _first_user(indicators)
    host = _first_host(indicators)
    ips = indicators.get("source_ips") or []
    multi_ip = len(ips) > 1

    ip_ref = ip or "the offending source IP"
    user_ref = user or "the targeted account"
    host_ref = host or "the affected host"

    immediate: list[str] = []
    investigation: list[str] = []
    hardening: list[str] = []

    if attack_type in {"brute_force", "credential_stuffing"}:
        immediate += [
            f"Block source IP {ip_ref} at the perimeter firewall"
            + (" (and the other offending IPs)" if multi_ip else ""),
            f"Temporarily lock or rate-limit logins for account {user_ref}",
        ]
        investigation += [
            f"Review auth logs for any *successful* login from {ip_ref}",
            f"Check whether {user_ref} authenticated successfully during the window",
        ]
        hardening += [
            "Enforce key-based SSH auth and disable password authentication",
            "Require MFA and deploy fail2ban/account-lockout thresholds",
        ]
    elif attack_type == "port_scan":
        immediate += [f"Block scanning source IP {ip_ref} at the firewall"]
        investigation += [
            f"Identify which services on {host_ref} responded to {ip_ref}",
            "Correlate the scan with any follow-on exploitation attempts",
        ]
        hardening += [
            "Close unused ports and restrict exposure via security groups",
            "Deploy network IDS signatures for horizontal/vertical scans",
        ]
    elif attack_type == "privilege_escalation":
        immediate += [
            f"Quarantine host {host_ref} and suspend account {user_ref}",
            "Revoke active sessions/tokens for the affected account",
        ]
        investigation += [
            f"Audit sudoers, new accounts, and UID-0 changes on {host_ref}",
            "Establish how initial access was obtained (preceding events)",
        ]
        hardening += [
            "Apply least-privilege and remove unnecessary sudo grants",
            "Enable auditd/EDR alerts on privilege changes",
        ]
    elif attack_type == "c2_beacon":
        immediate += [
            f"Block egress to {ip_ref} and isolate host {host_ref}",
        ]
        investigation += [
            f"Inspect {host_ref} for persistence and the beaconing process",
            "Pivot on the C2 IP/domain across all hosts",
        ]
        hardening += [
            "Enforce egress filtering and DNS monitoring",
            "Deploy EDR with beaconing/JA3 detection",
        ]
    elif attack_type == "web_app_attack":
        immediate += [
            f"Block source IP {ip_ref} and enable WAF blocking for {host_ref}",
        ]
        investigation += [
            f"Review web/app logs on {host_ref} for successful exploitation",
            "Check for web shells or unexpected file writes",
        ]
        hardening += [
            "Patch the affected application and validate input handling",
            "Deploy/tune a WAF and enable request logging",
        ]
    elif attack_type == "data_exfiltration":
        immediate += [
            f"Block egress to {ip_ref} and isolate host {host_ref}",
            "Suspend potentially compromised credentials",
        ]
        investigation += [
            f"Determine what data left {host_ref} and its sensitivity",
            "Trace the access path that enabled the transfer",
        ]
        hardening += [
            "Enforce DLP and egress controls on sensitive data stores",
            "Segment networks to limit lateral data access",
        ]
    else:  # unknown
        immediate += [
            f"Triage host {host_ref} and review activity from {ip_ref}",
        ]
        investigation += [
            f"Correlate the anomalous events on {host_ref} with known baselines",
            "Determine whether the activity is malicious or benign",
        ]
        hardening += [
            "Improve monitoring/alerting coverage for this signal",
        ]

    return {
        "immediate_containment": immediate,
        "investigation": investigation,
        "hardening": hardening,
    }
