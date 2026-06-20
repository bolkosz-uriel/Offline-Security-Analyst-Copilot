"""Incident enrichment flow (Milestone 4 / Hybrid).

Bridges the clustering output (:func:`fetch_incidents`) and the local LLM using a
*hybrid* approach:

1. Deterministic layer (:mod:`indicators`): computes hard IOCs/signals, an
   attack-type classification, a MITRE ATT&CK baseline and templated remediation
   seeds directly from the database -- value that exists even with no LLM.
2. LLM layer: a small, grounded prompt asks the model to narrate, prioritize and
   map the evidence into a structured :class:`IncidentReportSchema`.
3. Merge/fallback: the model's output is fused with the deterministic layer so a
   weak/small model still yields a specific, actionable report (the seeds and
   baseline backfill anything the model leaves empty).

The combined ``{indicators, attack_type, report{...}}`` payload is persisted into
the ``incidents`` table and returned to the API/UI.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from security_analyzer.config import Settings, get_settings
from security_analyzer.database import get_connection, init_db
from security_analyzer.llm_integration.client import (
    DEFAULT_HOST,
    DEFAULT_MODEL,
    OllamaClient,
)
from security_analyzer.llm_integration.indicators import (
    classify_attack_type,
    extract_indicators,
    is_valid_technique_id,
    mitre_baseline,
    remediation_seeds,
)
from security_analyzer.llm_integration.schemas import IncidentReportSchema
from security_analyzer.ml_pipeline.clustering import fetch_incidents
from security_analyzer.utils.logging_config import get_logger

logger = get_logger(__name__)

# Keep evidence tiny so a 1B-class SLM context window isn't blown out: the
# deterministic indicators carry the hard facts; the raw lines just provide a few
# concrete, deduped examples for grounding.
MAX_EVIDENCE_LINES = 10

_IPV4_RE = re.compile(r"(?:\d{1,3}\.){3}\d{1,3}")
_NUM_RE = re.compile(r"\d+")


class IncidentNotFoundError(LookupError):
    """Raised when no cluster matches the requested label."""


def _pattern_key(line: str) -> str:
    """Normalize a log line to a coarse pattern so near-identical lines collapse.

    IPs and numbers are masked, so 100 'Failed password ... from <ip> port <n>'
    lines reduce to a single representative pattern.
    """

    masked = _IPV4_RE.sub("<ip>", line)
    masked = _NUM_RE.sub("<n>", masked)
    return masked.strip().lower()


def _gather_evidence(
    conn: Any,
    members: list[dict[str, Any]],
    *,
    notable: list[str] | None = None,
    max_lines: int = MAX_EVIDENCE_LINES,
) -> list[str]:
    """Collect a small set of DEDUPED, representative raw log lines for a cluster.

    Prioritizes ``notable`` lines (successful logins, privilege/web/exfil markers)
    then fills with one example per distinct line pattern from the cluster's hosts.
    """

    lines: list[str] = []
    seen_patterns: set[str] = set()

    def _add(text: str | None) -> None:
        if not text:
            return
        clean = str(text).strip()
        if not clean:
            return
        key = _pattern_key(clean)
        if key in seen_patterns:
            return
        seen_patterns.add(key)
        lines.append(clean)

    for line in notable or []:
        if len(lines) >= max_lines:
            break
        _add(line)

    hostnames = sorted({m["hostname"] for m in members if m.get("hostname")})
    if hostnames and len(lines) < max_lines:
        try:
            placeholders = ", ".join("?" for _ in hostnames)
            rows = conn.execute(
                f"""
                SELECT r.raw_text
                FROM parsed_logs p
                JOIN raw_logs r ON r.id = p.raw_log_id
                WHERE p.hostname IN ({placeholders})
                ORDER BY p.timestamp
                """,
                hostnames,
            ).fetchall()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("_gather_evidence: fetch failed: %s", exc)
            rows = []
        for (raw_text,) in rows:
            if len(lines) >= max_lines:
                break
            _add(raw_text)

    return lines[:max_lines]


def _format_indicators(indicators: dict[str, Any], attack_type: str) -> str:
    """Render the deterministic facts as a compact, model-friendly block."""

    counts = indicators.get("counts", {})
    tw = indicators.get("time_window", {})

    def _fmt_pairs(items: list[dict], key: str) -> str:
        return (
            ", ".join(f"{i[key]}({i['count']})" for i in items[:5]) or "none"
        )

    lines = [
        f"Detected attack type (heuristic): {attack_type}",
        f"Time window: {tw.get('start') or '?'} -> {tw.get('end') or '?'}",
        f"Affected hosts: {', '.join(indicators.get('hosts') or []) or 'unknown'}",
        f"Top source IPs: {_fmt_pairs(indicators.get('source_ips', []), 'ip')}",
        f"Top target users: {_fmt_pairs(indicators.get('target_users', []), 'user')}",
        f"Top ports: {_fmt_pairs(indicators.get('ports', []), 'port')}",
        (
            "Counts: total={total_events} failed_auth={failed_auth} "
            "success_auth={success_auth} distinct_ips={distinct_source_ips} "
            "errors={error_count} warnings={warning_count}"
        ).format(**{**{
            "total_events": 0, "failed_auth": 0, "success_auth": 0,
            "distinct_source_ips": 0, "error_count": 0, "warning_count": 0,
        }, **counts}),
    ]
    return "\n".join(lines)


def build_prompt(
    incident: dict[str, Any],
    indicators: dict[str, Any],
    attack_type: str,
    seeds: dict[str, list[str]],
    evidence: list[str],
) -> str:
    """Build a compact, grounded prompt for a small LLM.

    Strategy for small models: lead with the deterministic facts (so the model
    doesn't have to count), give only a handful of deduped raw lines, state the
    required JSON structure plus one concise example, and forbid generic filler.
    """

    facts = _format_indicators(indicators, attack_type)
    evidence_block = (
        "\n".join(f"- {line}" for line in evidence)
        if evidence
        else "(no raw log lines available)"
    )
    seed_block = "\n".join(
        f"- {s}"
        for s in (
            seeds.get("immediate_containment", [])
            + seeds.get("investigation", [])
            + seeds.get("hardening", [])
        )[:6]
    ) or "(none)"

    example = (
        '{"title":"SSH brute-force from 203.0.113.7 against atk01",'
        '"summary":"203.0.113.7 made 47 failed SSH logins for root on atk01 '
        'between 10:10 and 10:13, then a successful login at 10:14.",'
        '"severity":"high","confidence":0.9,'
        '"mitre_attack":[{"technique_id":"T1110","technique_name":"Brute Force",'
        '"tactic":"Credential Access"}],'
        '"attack_chain":[{"order":1,"timestamp":"2026-06-18T10:10:00",'
        '"actor":"203.0.113.7","action":"Repeated failed SSH logins for root",'
        '"target":"atk01","technique_id":"T1110"}],'
        '"remediation":{"immediate_containment":["Block 203.0.113.7 at the firewall"],'
        '"investigation":["Check for successful logins from 203.0.113.7"],'
        '"hardening":["Disable SSH password auth"]},'
        '"affected_assets":["atk01"],'
        '"false_positive_likelihood":"low",'
        '"false_positive_rationale":"Volume and pattern are clearly malicious."}'
    )

    return (
        "Analyze ONE cluster of anomalous security events and produce a structured "
        "incident report as JSON.\n\n"
        "FACTS (computed deterministically from the logs -- trust these):\n"
        f"{facts}\n\n"
        "Representative raw log lines (deduplicated):\n"
        f"{evidence_block}\n\n"
        "Candidate remediation seeds (refine these; do not invent unrelated ones):\n"
        f"{seed_block}\n\n"
        "INSTRUCTIONS:\n"
        "- Be SPECIFIC: cite concrete IPs, users, hosts, timestamps and ports from "
        "the FACTS above. Do NOT use generic filler like 'an attacker did "
        "something'.\n"
        "- Confirm/extend the MITRE techniques; use real ATT&CK ids (e.g. T1110).\n"
        "- Order the attack_chain chronologically; each step says who did what to "
        "which host.\n"
        "- Split remediation into immediate_containment, investigation, hardening.\n"
        "- Set severity yourself based on impact. Keep summary to 1-3 sentences.\n"
        "- Respond with ONLY the JSON object, matching this example shape:\n"
        f"{example}\n"
    )


def _get_incident_by_label(settings: Settings, cluster_label: int) -> dict[str, Any]:
    incidents = fetch_incidents(settings)
    for inc in incidents:
        if int(inc["cluster_label"]) == int(cluster_label):
            return inc
    raise IncidentNotFoundError(
        f"No cluster found with label {cluster_label}. Run clustering first."
    )


def _step_to_text(step: dict[str, Any]) -> str:
    """Render a structured attack-chain step as a one-line human-readable string."""

    actor = step.get("actor")
    action = step.get("action") or "activity"
    target = step.get("target")
    tid = step.get("technique_id")
    parts = []
    if actor:
        parts.append(f"{actor}:")
    parts.append(action)
    if target:
        parts.append(f"-> {target}")
    text = " ".join(parts)
    if tid:
        text += f" [{tid}]"
    return text


def _known_entities(indicators: dict[str, Any]) -> set[str]:
    """All concrete IOC tokens (IPs/users/hosts) the analysis is allowed to cite."""

    ents: set[str] = set()
    for item in indicators.get("source_ips") or []:
        if item.get("ip"):
            ents.add(str(item["ip"]))
    for item in indicators.get("target_users") or []:
        if item.get("user"):
            ents.add(str(item["user"]))
    for host in indicators.get("hosts") or []:
        if host:
            ents.add(str(host))
    return ents


def _has_fabricated_ip(text: str | None, entities: set[str]) -> bool:
    """True if ``text`` cites an IPv4 address that isn't a real IOC for this cluster.

    This is the strongest tell that a small model parroted the prompt's example
    instead of the real evidence.
    """

    return any(ip not in entities for ip in _IPV4_RE.findall(text or ""))


def _is_grounded(text: str | None, entities: set[str]) -> bool:
    """True if ``text`` is anchored in this cluster's real IOCs.

    Requires (a) at least one real IOC token is cited and (b) no fabricated IP is
    present. The IP check matters because a common token like ``root`` would
    otherwise "ground" a summary that actually invents the IPs and hosts.
    """

    if not entities:
        return True
    if _has_fabricated_ip(text, entities):
        return False
    return any(ent in (text or "") for ent in entities)


def _bucket_grounded(lines: list[str], entities: set[str]) -> list[str]:
    """Drop remediation lines that cite an IP not in the real IOC set.

    Guards against a small model parroting an example IP/host: a line referencing
    a fabricated address is removed so we don't hand an analyst a wrong action.
    """

    kept: list[str] = []
    for line in lines:
        ips = _IPV4_RE.findall(line)
        if any(ip not in entities for ip in ips):
            continue
        kept.append(line)
    return kept


def _deterministic_summary(indicators: dict[str, Any], attack_type: str) -> str:
    """Build a concrete summary straight from the IOCs (LLM-independent fallback)."""

    counts = indicators.get("counts", {}) or {}
    tw = indicators.get("time_window", {}) or {}
    ip = (indicators.get("source_ips") or [{}])[0].get("ip")
    user = (indicators.get("target_users") or [{}])[0].get("user")
    hosts = indicators.get("hosts") or []
    label = attack_type.replace("_", " ")

    bits = [f"Detected {label} affecting {', '.join(hosts) or 'one or more hosts'}"]
    if ip:
        bits.append(f"top source {ip}")
    if user:
        bits.append(f"targeting {user}")
    head = ", ".join(bits)
    detail = (
        f"{counts.get('total_events', 0)} events "
        f"({counts.get('failed_auth', 0)} failed / "
        f"{counts.get('success_auth', 0)} successful auth, "
        f"{counts.get('distinct_source_ips', 0)} distinct IPs)"
    )
    window = ""
    if tw.get("start"):
        window = f" between {tw.get('start')} and {tw.get('end')}"
    return f"{head}. {detail}{window}."


def _deterministic_chain(
    indicators: dict[str, Any], attack_type: str, techniques: list[dict[str, str]]
) -> list[dict[str, Any]]:
    """Build a best-effort attack chain from IOCs when the LLM gives none."""

    tw = indicators.get("time_window", {})
    counts = indicators.get("counts", {})
    ip = (indicators.get("source_ips") or [{}])[0].get("ip")
    user = (indicators.get("target_users") or [{}])[0].get("user")
    host = (indicators.get("hosts") or [None])[0]
    base_tid = techniques[0]["technique_id"] if techniques else None

    steps: list[dict[str, Any]] = []
    failed = int(counts.get("failed_auth", 0) or 0)
    success = int(counts.get("success_auth", 0) or 0)
    total = int(counts.get("total_events", 0) or 0)

    if ip:
        steps.append(
            {
                "timestamp": tw.get("start"),
                "actor": ip,
                "action": f"Source {ip} generated {total} anomalous events",
                "target": host,
                "technique_id": base_tid,
            }
        )
    if failed > 0:
        steps.append(
            {
                "timestamp": tw.get("start"),
                "actor": ip,
                "action": (
                    f"{failed} failed authentication attempts"
                    + (f" targeting {user}" if user else "")
                ),
                "target": host,
                "technique_id": base_tid or "T1110",
            }
        )
    if indicators.get("signals", {}).get("success_after_failure") or (
        success > 0 and failed > 0
    ):
        steps.append(
            {
                "timestamp": tw.get("end"),
                "actor": ip,
                "action": (
                    f"Successful authentication"
                    + (f" as {user}" if user else "")
                    + " following the failures (possible compromise)"
                ),
                "target": host,
                "technique_id": "T1078",
            }
        )
    if not steps:
        steps.append(
            {
                "timestamp": tw.get("start"),
                "actor": ip,
                "action": indicators.get("notable_events", ["Anomalous activity observed"])[0]
                if indicators.get("notable_events")
                else "Anomalous activity observed",
                "target": host,
                "technique_id": base_tid,
            }
        )
    for i, step in enumerate(steps, start=1):
        step["order"] = i
    return steps


def _finalize_report(
    report: IncidentReportSchema,
    indicators: dict[str, Any],
    attack_type: str,
    seeds: dict[str, list[str]],
    baseline: list[dict[str, str]],
) -> dict[str, Any]:
    """Fuse the LLM report with the deterministic layer into the final contract."""

    # --- MITRE: keep valid LLM techniques, then backfill with the baseline ---
    techniques: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for t in report.mitre_attack:
        tid = (t.technique_id or "").strip()
        if is_valid_technique_id(tid) and tid not in seen_ids:
            seen_ids.add(tid)
            techniques.append(
                {
                    "technique_id": tid,
                    "technique_name": t.technique_name or "",
                    "tactic": t.tactic or "",
                }
            )
    for t in baseline:
        if t["technique_id"] not in seen_ids:
            seen_ids.add(t["technique_id"])
            techniques.append(dict(t))

    # --- Grounding: small models sometimes parrot the prompt's example, citing
    # IPs/hosts that aren't in this cluster. When the LLM's prose isn't grounded
    # in the real IOCs we fall back to deterministic, fact-derived content so the
    # analyst is never handed a confidently-wrong narrative. ---------------------
    entities = _known_entities(indicators)
    summary_grounded = _is_grounded(report.summary, entities)
    final_summary = (
        report.summary if summary_grounded else _deterministic_summary(indicators, attack_type)
    )
    # A fabricated narrative must not keep a polished LLM title.
    title_grounded = summary_grounded and _is_grounded(report.title, entities)
    final_title = (
        report.title
        if title_grounded
        else f"{attack_type.replace('_', ' ').title()} on "
        f"{', '.join(indicators.get('hosts') or ['unknown host'])}"
    )

    # --- Attack chain: keep only steps grounded in real IOCs, else deterministic.
    chain: list[dict[str, Any]] = []
    for step in report.attack_chain:
        action = (step.action or "").strip()
        if not action:
            continue
        actor_ok = not step.actor or step.actor in entities
        target_ok = not step.target or step.target in entities
        if entities and not (actor_ok and target_ok):
            # Fabricated actor/target (e.g. copied from the example) -> drop.
            continue
        chain.append(
            {
                "order": step.order,
                "timestamp": step.timestamp,
                "actor": step.actor,
                "action": action,
                "target": step.target,
                "technique_id": step.technique_id
                if step.technique_id and is_valid_technique_id(step.technique_id)
                else None,
            }
        )
    if not chain:
        chain = _deterministic_chain(indicators, attack_type, techniques)
    for i, step in enumerate(chain, start=1):
        step["order"] = i

    # --- Remediation: drop fabricated-IP lines; backfill empty buckets w/ seeds.
    if summary_grounded:
        containment = _bucket_grounded(
            report.remediation.immediate_containment, entities
        ) or seeds["immediate_containment"]
        investigation = _bucket_grounded(
            report.remediation.investigation, entities
        ) or seeds["investigation"]
    else:
        # Ungrounded model output: trust the deterministic seeds for the
        # IOC-specific buckets entirely.
        containment = seeds["immediate_containment"]
        investigation = seeds["investigation"]
    hardening = (
        _bucket_grounded(report.remediation.hardening, entities)
        or seeds["hardening"]
    )
    remediation = {
        "immediate_containment": containment,
        "investigation": investigation,
        "hardening": hardening,
    }

    affected_assets = [
        a for a in (report.affected_assets or []) if a in entities
    ] or list(indicators.get("hosts") or [])

    timeline = [_step_to_text(s) for s in chain]
    flat_remediation = (
        remediation["immediate_containment"]
        + remediation["investigation"]
        + remediation["hardening"]
    )

    return {
        "title": final_title,
        "summary": final_summary,
        "severity": report.severity.value,
        "confidence": report.confidence,
        "mitre_attack": techniques,
        "attack_chain": chain,
        "remediation": remediation,
        "affected_assets": affected_assets,
        "false_positive_likelihood": report.false_positive_likelihood.value,
        "false_positive_rationale": report.false_positive_rationale,
        # Back-compat convenience fields.
        "attack_chain_timeline": timeline,
        "remediation_steps": flat_remediation,
    }


def _persist_incident(
    settings: Settings,
    cluster_id: int,
    indicators: dict[str, Any],
    attack_type: str,
    final: dict[str, Any],
    metadata: dict[str, Any],
) -> int:
    """Upsert the combined analysis for ``cluster_id`` into ``incidents``."""

    conn = get_connection(settings)
    try:
        conn.execute("DELETE FROM incidents WHERE cluster_id = ?", [cluster_id])
        new_id = conn.execute(
            """
            INSERT INTO incidents
                (cluster_id, summary, attack_chain_timeline, remediation_steps,
                 llm_analysis_metadata, title, severity, confidence, attack_type,
                 indicators, mitre_attack, attack_chain, remediation,
                 affected_assets, false_positive)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            RETURNING id
            """,
            [
                cluster_id,
                final["summary"],
                json.dumps(final["attack_chain_timeline"]),
                json.dumps(final["remediation_steps"]),
                json.dumps(metadata),
                final["title"],
                final["severity"],
                float(final["confidence"]),
                attack_type,
                json.dumps(indicators),
                json.dumps(final["mitre_attack"]),
                json.dumps(final["attack_chain"]),
                json.dumps(final["remediation"]),
                json.dumps(final["affected_assets"]),
                json.dumps(
                    {
                        "likelihood": final["false_positive_likelihood"],
                        "rationale": final["false_positive_rationale"],
                    }
                ),
            ],
        ).fetchone()[0]
        conn.commit()
        return int(new_id)
    finally:
        conn.close()


def analyze_incident(
    cluster_label: int,
    settings: Settings | None = None,
    *,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    """Enrich a single cluster with a hybrid (deterministic + LLM) incident report.

    Computes deterministic IOCs/signals, classifies the attack type, builds a
    MITRE baseline + remediation seeds, asks the LLM for a structured report,
    fuses everything with fallbacks, persists it, and returns the combined
    ``{indicators, attack_type, report{...}}`` payload (plus back-compat
    top-level fields).

    Raises
    ------
    IncidentNotFoundError
        If ``cluster_label`` does not match any cluster.
    OllamaUnavailableError / OllamaResponseError
        Propagated from the client; the API layer maps these to clean HTTP errors.
    """

    settings = settings or get_settings()
    init_db(settings)

    incident = _get_incident_by_label(settings, cluster_label)
    cluster_id = int(incident["cluster_id"])

    conn = get_connection(settings)
    try:
        indicators = extract_indicators(conn, incident)
        evidence = _gather_evidence(
            conn, incident["members"], notable=indicators.get("notable_events")
        )
    finally:
        conn.close()

    attack_type = classify_attack_type(indicators, indicators.get("counts"))
    seeds = remediation_seeds(attack_type, indicators)
    baseline = mitre_baseline(attack_type, indicators)

    prompt = build_prompt(incident, indicators, attack_type, seeds, evidence)
    client = client or OllamaClient(
        model=model or getattr(settings, "ollama_model", None) or DEFAULT_MODEL,
        host=getattr(settings, "ollama_host", None) or DEFAULT_HOST,
    )

    logger.info(
        "Requesting LLM analysis for cluster_label=%s "
        "(model=%s, attack_type=%s, evidence_lines=%d)",
        cluster_label,
        client.model,
        attack_type,
        len(evidence),
    )
    report = client.summarize_incident(prompt)
    final = _finalize_report(report, indicators, attack_type, seeds, baseline)

    metadata = {
        "model": client.model,
        "host": client.host,
        "device": client.device.resolved,
        "prompt": prompt,
        "title": final["title"],
        "severity": final["severity"],
        "confidence": final["confidence"],
        "attack_type": attack_type,
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "evidence_line_count": len(evidence),
    }
    incident_id = _persist_incident(
        settings, cluster_id, indicators, attack_type, final, metadata
    )

    logger.info(
        "Persisted incident id=%d for cluster_label=%s (severity=%s, attack_type=%s).",
        incident_id,
        cluster_label,
        final["severity"],
        attack_type,
    )

    return {
        "incident_id": incident_id,
        "cluster_id": cluster_id,
        "cluster_label": int(cluster_label),
        "attack_type": attack_type,
        "indicators": indicators,
        "report": {
            "title": final["title"],
            "summary": final["summary"],
            "severity": final["severity"],
            "confidence": final["confidence"],
            "mitre_attack": final["mitre_attack"],
            "attack_chain": final["attack_chain"],
            "remediation": final["remediation"],
            "affected_assets": final["affected_assets"],
            "false_positive_likelihood": final["false_positive_likelihood"],
            "false_positive_rationale": final["false_positive_rationale"],
        },
        # Back-compat top-level fields (kept for existing UI/clients).
        "title": final["title"],
        "summary": final["summary"],
        "severity": final["severity"],
        "confidence": final["confidence"],
        "attack_chain_timeline": final["attack_chain_timeline"],
        "remediation_steps": final["remediation_steps"],
        "llm_analysis_metadata": metadata,
    }


def fetch_persisted_analyses(
    settings: Settings | None = None,
) -> dict[int, dict[str, Any]]:
    """Return persisted combined analyses keyed by ``cluster_label``.

    Lets ``GET /incidents`` re-attach prior analysis so a UI reload keeps context.
    Best-effort: tolerates pre-existing rows that lack the newer columns.
    """

    settings = settings or get_settings()
    init_db(settings)
    conn = get_connection(settings)
    try:
        try:
            rows = conn.execute(
                """
                SELECT c.cluster_label, i.id, i.cluster_id, i.summary,
                       i.attack_chain_timeline, i.remediation_steps,
                       i.llm_analysis_metadata, i.title, i.severity, i.confidence,
                       i.attack_type, i.indicators, i.mitre_attack, i.attack_chain,
                       i.remediation, i.affected_assets, i.false_positive
                FROM incidents i
                JOIN clusters c ON c.id = i.cluster_id
                """
            ).fetchall()
        except Exception as exc:  # pragma: no cover - legacy schema fallback
            logger.warning("fetch_persisted_analyses: query failed: %s", exc)
            return {}
    finally:
        conn.close()

    def _loads(value: Any, default: Any) -> Any:
        if value is None:
            return default
        if isinstance(value, (list, dict)):
            return value
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return default

    analyses: dict[int, dict[str, Any]] = {}
    for row in rows:
        (
            label, incident_id, cluster_id, summary, timeline_json, remediation_json,
            metadata_json, title, severity, confidence, attack_type, indicators_json,
            mitre_json, chain_json, remediation_obj_json, assets_json, fp_json,
        ) = row
        metadata = _loads(metadata_json, {}) or {}
        fp = _loads(fp_json, {}) or {}
        analyses[int(label)] = {
            "incident_id": int(incident_id),
            "cluster_id": int(cluster_id),
            "cluster_label": int(label),
            "attack_type": attack_type or "unknown",
            "indicators": _loads(indicators_json, {}) or {},
            "report": {
                "title": title or metadata.get("title") or f"Incident for cluster {label}",
                "summary": summary or "",
                "severity": severity or metadata.get("severity") or "medium",
                "confidence": confidence
                if confidence is not None
                else metadata.get("confidence"),
                "mitre_attack": _loads(mitre_json, []) or [],
                "attack_chain": _loads(chain_json, []) or [],
                "remediation": _loads(remediation_obj_json, {}) or {},
                "affected_assets": _loads(assets_json, []) or [],
                "false_positive_likelihood": fp.get("likelihood", "low"),
                "false_positive_rationale": fp.get("rationale", ""),
            },
            "title": title or "",
            "summary": summary or "",
            "severity": severity or metadata.get("severity") or "medium",
            "confidence": confidence,
            "attack_chain_timeline": _loads(timeline_json, []) or [],
            "remediation_steps": _loads(remediation_json, []) or [],
            "llm_analysis_metadata": metadata,
        }
    return analyses
