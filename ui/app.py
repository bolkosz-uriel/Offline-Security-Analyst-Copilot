"""Streamlit dashboard for the Offline Security Analyst Copilot.

Talks to the FastAPI backend over HTTP. The API base URL is configured via the
``API_BASE_URL`` environment variable (default ``http://127.0.0.1:8000``), which
docker-compose sets to ``http://api:8000``.
"""

from __future__ import annotations

import concurrent.futures
import html
import os
import re
import time
from typing import Any

import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = 30  # seconds
# Big models on CPU can take several minutes; give the analyze call ample room.
LLM_TIMEOUT = 600

SEVERITY_COLORS = {
    "critical": "#e23744",
    "high": "#f56a3c",
    "medium": "#f0ad4e",
    "low": "#3fb950",
    "info": "#58a6ff",
}

ATTACK_TYPE_LABELS = {
    "brute_force": "Brute Force",
    "credential_stuffing": "Credential Stuffing",
    "port_scan": "Port Scan",
    "privilege_escalation": "Privilege Escalation",
    "c2_beacon": "C2 Beacon",
    "web_app_attack": "Web App Attack",
    "data_exfiltration": "Data Exfiltration",
    "unknown": "Unclassified",
}


# --------------------------------------------------------------------------- #
# HTTP helpers
# --------------------------------------------------------------------------- #
def _url(path: str) -> str:
    return f"{API_BASE_URL}{path}"


def api_get(path: str, params: dict[str, Any] | None = None) -> tuple[Any, str | None]:
    """GET a JSON endpoint. Returns ``(data, error)``; one is always None."""

    try:
        resp = requests.get(_url(path), params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        return resp.json(), None
    except requests.exceptions.ConnectionError:
        return None, f"Could not reach the API at {API_BASE_URL}. Is it running?"
    except requests.exceptions.Timeout:
        return None, f"Request to {path} timed out after {REQUEST_TIMEOUT}s."
    except requests.exceptions.HTTPError as exc:
        return None, f"API returned {exc.response.status_code} for {path}: {exc.response.text}"
    except requests.exceptions.RequestException as exc:
        return None, f"Request to {path} failed: {exc}"
    except ValueError:
        return None, f"API returned a non-JSON response for {path}."


def api_post(
    path: str, payload: dict[str, Any], timeout: int = REQUEST_TIMEOUT
) -> tuple[Any, str | None]:
    """POST JSON to an endpoint. Returns ``(data, error)``; one is always None."""

    try:
        resp = requests.post(_url(path), json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json(), None
    except requests.exceptions.ConnectionError:
        return None, f"Could not reach the API at {API_BASE_URL}. Is it running?"
    except requests.exceptions.Timeout:
        return None, f"Request to {path} timed out after {timeout}s."
    except requests.exceptions.HTTPError as exc:
        return None, f"API returned {exc.response.status_code} for {path}: {exc.response.text}"
    except requests.exceptions.RequestException as exc:
        return None, f"Request to {path} failed: {exc}"
    except ValueError:
        return None, f"API returned a non-JSON response for {path}."


def api_get_bytes(path: str) -> tuple[bytes | None, str | None]:
    """GET a binary endpoint (e.g. a PDF). Returns ``(content, error)``."""

    try:
        resp = requests.get(_url(path), timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        return resp.content, None
    except requests.exceptions.ConnectionError:
        return None, f"Could not reach the API at {API_BASE_URL}. Is it running?"
    except requests.exceptions.Timeout:
        return None, f"Request to {path} timed out after {REQUEST_TIMEOUT}s."
    except requests.exceptions.HTTPError as exc:
        return None, f"API returned {exc.response.status_code} for {path}: {exc.response.text}"
    except requests.exceptions.RequestException as exc:
        return None, f"Request to {path} failed: {exc}"


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #
def severity_badge(severity: str | None) -> str:
    """Return HTML for a colored severity pill."""

    label = (severity or "unknown").strip()
    color = SEVERITY_COLORS.get(label.lower(), "#8b949e")
    return (
        f"<span style='background:{color}22;color:{color};border:1px solid {color};"
        f"padding:2px 10px;border-radius:999px;font-size:0.78rem;font-weight:600;"
        f"text-transform:uppercase;letter-spacing:0.04em;'>{label}</span>"
    )


def attack_type_badge(attack_type: str | None) -> str:
    """Return HTML for an attack-type pill."""

    key = (attack_type or "unknown").strip().lower()
    label = ATTACK_TYPE_LABELS.get(key, key.replace("_", " ").title())
    color = "#8b949e" if key == "unknown" else "#bc8cff"
    return (
        f"<span style='background:{color}22;color:{color};border:1px solid {color};"
        f"padding:3px 12px;border-radius:999px;font-size:0.82rem;font-weight:600;"
        f"letter-spacing:0.02em;'>{html.escape(label)}</span>"
    )


def mitre_chips(techniques: list[dict[str, Any]]) -> str:
    """Return HTML chips for a list of MITRE ATT&CK techniques."""

    chips = []
    for t in techniques:
        if not isinstance(t, dict):
            continue
        tid = html.escape(str(t.get("technique_id", "")))
        name = html.escape(str(t.get("technique_name", "")))
        tactic = html.escape(str(t.get("tactic", "")))
        chips.append(
            f"<span title='{tactic}' style='display:inline-block;background:#1f6feb22;"
            f"color:#58a6ff;border:1px solid #1f6feb;padding:3px 10px;border-radius:6px;"
            f"margin:2px 4px 2px 0;font-size:0.78rem;'>"
            f"<b>{tid}</b> {name}</span>"
        )
    return "".join(chips) if chips else "<span style='color:#8b949e;'>none mapped</span>"


def _model_size_billions(model: str | None) -> float:
    """Best-effort parse of a model's parameter count (in billions) from its tag."""

    if not model:
        return 7.0
    tag = model.split(":")[-1] if ":" in model else model
    match = re.search(r"(\d+(?:\.\d+)?)\s*b", tag.lower())
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass
    return 7.0


def estimate_analysis_seconds(model: str | None, device: str | None) -> tuple[int, int]:
    """Coarse (estimate, error-margin) seconds for an analyze call by model+device."""

    size = _model_size_billions(model)
    gpu = (device or "").lower() == "gpu"
    if size <= 3:
        return (5, 4) if gpu else (35, 25)
    if size <= 16:
        return (25, 15) if gpu else (150, 90)
    return (60, 40) if gpu else (300, 180)


def run_analyze_with_progress(
    label: int, model: str | None, device: str | None
) -> tuple[Any, str | None]:
    """Run the blocking analyze POST on a background thread while animating a
    progress bar against an estimated duration (capped at 95% until it returns).

    Uses a thread + short sleep-poll loop so the UI shows live elapsed time and
    never freezes into an unresponsive state.
    """

    estimate, margin = estimate_analysis_seconds(model, device)
    payload: dict[str, Any] = {"model": model} if model else {}

    progress = st.progress(
        0.0, text=f"Starting analysis… estimated ~{estimate}s (±{margin}s)"
    )
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(
        api_post, f"/api/v1/incidents/{label}/analyze", payload, LLM_TIMEOUT
    )

    start = time.time()
    try:
        while not future.done():
            elapsed = time.time() - start
            frac = min(0.95, elapsed / max(estimate, 1))
            progress.progress(
                frac,
                text=(
                    f"Analyzing with `{model or 'default'}`… "
                    f"{elapsed:0.0f}s elapsed · estimate ~{estimate}s (±{margin}s)"
                ),
            )
            time.sleep(0.2)
        data, err = future.result()
    finally:
        executor.shutdown(wait=False)

    total = time.time() - start
    progress.progress(1.0, text=f"Completed in {total:0.0f}s.")
    return data, err


def render_ioc_panel(indicators: dict[str, Any]) -> None:
    """Render the Indicators / IOCs panel (IPs, users, ports, counts, window)."""

    if not indicators:
        return
    counts = indicators.get("counts", {}) or {}
    tw = indicators.get("time_window", {}) or {}

    st.markdown("**Indicators / IOCs**")
    mcols = st.columns(6)
    mcols[0].metric("Total events", counts.get("total_events", 0))
    mcols[1].metric("Failed auth", counts.get("failed_auth", 0))
    mcols[2].metric("Success auth", counts.get("success_auth", 0))
    mcols[3].metric("Distinct IPs", counts.get("distinct_source_ips", 0))
    mcols[4].metric("Errors", counts.get("error_count", 0))
    mcols[5].metric("Warnings", counts.get("warning_count", 0))

    start, end = tw.get("start"), tw.get("end")
    if start or end:
        st.caption(f"Time window: {start or '?'} → {end or '?'}")

    cols = st.columns(3)
    with cols[0]:
        ips = indicators.get("source_ips") or []
        st.caption("Top source IPs")
        if ips:
            st.dataframe(pd.DataFrame(ips), hide_index=True, use_container_width=True)
        else:
            st.write("—")
    with cols[1]:
        users = indicators.get("target_users") or []
        st.caption("Top target users")
        if users:
            st.dataframe(pd.DataFrame(users), hide_index=True, use_container_width=True)
        else:
            st.write("—")
    with cols[2]:
        ports = indicators.get("ports") or []
        st.caption("Top ports")
        if ports:
            st.dataframe(pd.DataFrame(ports), hide_index=True, use_container_width=True)
        else:
            st.write("—")

    notable = indicators.get("notable_events") or []
    if notable:
        with st.container(border=True):
            st.markdown("**Notable events**")
            for line in notable:
                st.code(line, language=None)


def _attack_path_dot(attack_chain: list[dict[str, Any]]) -> str:
    """Build a Graphviz DOT digraph string for the attack chain (renders client-side)."""

    def esc(text: Any) -> str:
        return str(text).replace("\\", " ").replace('"', "'").replace("\n", " ")

    lines = [
        "digraph attack_path {",
        "rankdir=LR;",
        'bgcolor="transparent";',
        'node [shape=box, style="rounded,filled", fillcolor="#161b26", '
        'color="#30363d", fontcolor="#e6edf3", fontname="Helvetica", fontsize=10];',
        'edge [color="#8b949e", arrowsize=0.8];',
    ]
    node_ids: list[str] = []
    for i, step in enumerate(attack_chain):
        if not isinstance(step, dict):
            continue
        nid = f"n{i}"
        node_ids.append(nid)
        actor = step.get("actor")
        target = step.get("target")
        tid = step.get("technique_id")
        action = esc(step.get("action") or "activity")
        label_parts = [f"{step.get('order', i + 1)}. {action}"]
        meta = []
        if actor:
            meta.append(f"from {esc(actor)}")
        if target:
            meta.append(f"→ {esc(target)}")
        if meta:
            label_parts.append(" ".join(meta))
        if tid:
            label_parts.append(f"[{esc(tid)}]")
        label = "\\n".join(label_parts)
        lines.append(f'{nid} [label="{label}"];')
    for a, b in zip(node_ids, node_ids[1:]):
        lines.append(f"{a} -> {b};")
    lines.append("}")
    return "\n".join(lines)


def _attack_path_html(attack_chain: list[dict[str, Any]]) -> str:
    """Clean HTML/CSS horizontal stepper fallback (no Graphviz dependency)."""

    cards = []
    for i, step in enumerate(attack_chain):
        if not isinstance(step, dict):
            continue
        action = html.escape(str(step.get("action") or "activity"))
        actor = html.escape(str(step.get("actor") or ""))
        target = html.escape(str(step.get("target") or ""))
        tid = html.escape(str(step.get("technique_id") or ""))
        order = step.get("order", i + 1)
        meta = " ".join(
            p for p in [f"from {actor}" if actor else "", f"→ {target}" if target else ""] if p
        )
        tech = (
            f"<div style='color:#58a6ff;font-size:0.72rem;margin-top:4px;'>{tid}</div>"
            if tid
            else ""
        )
        cards.append(
            f"<div style='flex:0 0 auto;max-width:240px;background:#161b26;"
            f"border:1px solid #30363d;border-radius:10px;padding:10px 12px;'>"
            f"<div style='color:#bc8cff;font-weight:600;font-size:0.75rem;'>STEP {order}</div>"
            f"<div style='color:#e6edf3;font-size:0.85rem;margin-top:2px;'>{action}</div>"
            f"<div style='color:#8b949e;font-size:0.74rem;margin-top:4px;'>{meta}</div>"
            f"{tech}</div>"
        )
    joined = (
        "<div style='color:#8b949e;font-size:1.4rem;align-self:center;'>→</div>".join(
            cards
        )
    )
    return (
        "<div style='display:flex;flex-wrap:nowrap;gap:8px;overflow-x:auto;"
        f"padding:6px 2px 12px 2px;align-items:stretch;'>{joined}</div>"
    )


def render_attack_path(attack_chain: list[dict[str, Any]]) -> None:
    """Render the visual attack path, preferring Graphviz with an HTML fallback."""

    chain = [s for s in (attack_chain or []) if isinstance(s, dict)]
    if not chain:
        return
    st.markdown("**Attack path**")
    try:
        st.graphviz_chart(_attack_path_dot(chain), use_container_width=True)
    except Exception:
        # Graphviz unavailable / import issue (e.g. a Python 3.14 incompat):
        # degrade to a clean HTML/CSS horizontal stepper.
        st.markdown(_attack_path_html(chain), unsafe_allow_html=True)


def render_remediation(remediation: dict[str, Any]) -> None:
    """Render prioritized remediation as three labeled sections."""

    sections = [
        ("🛑 Immediate containment", remediation.get("immediate_containment")),
        ("🔍 Investigation", remediation.get("investigation")),
        ("🛡️ Hardening", remediation.get("hardening")),
    ]
    if not any(items for _, items in sections):
        return
    st.markdown("**Prioritized remediation**")
    for heading, items in sections:
        if not items:
            continue
        st.markdown(f"_{heading}_")
        for step in items:
            st.markdown(f"- {step}")


def inject_css() -> None:
    st.markdown(
        """
        <style>
            .block-container { padding-top: 2.2rem; max-width: 1200px; }
            section[data-testid="stSidebar"] { border-right: 1px solid #21262d; }
            h1, h2, h3 { letter-spacing: -0.01em; }
            div[data-testid="stMetric"] {
                background: #161b26;
                border: 1px solid #21262d;
                border-radius: 12px;
                padding: 14px 18px;
            }
            div[data-testid="stMetricLabel"] p { color: #8b949e; }
            .stButton button, .stDownloadButton button { border-radius: 8px; }
            .sa-card {
                background: #161b26;
                border: 1px solid #21262d;
                border-radius: 12px;
                padding: 16px 18px;
                margin-bottom: 8px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_model_selector() -> None:
    """Sidebar picker for the Ollama model used in incident analysis.

    Stores the choice in ``st.session_state['analysis_model']`` so it applies
    app-wide. Falls back to free text when Ollama is unreachable / has no models.
    """

    st.caption("Analysis model")
    data, err = api_get("/api/v1/ollama/models")
    models = (data or {}).get("models") or []
    default = (data or {}).get("default") or "llama3.2:1b"

    if err or not models:
        st.session_state.setdefault("analysis_model", default)
        st.session_state["analysis_model"] = st.text_input(
            "Ollama model",
            value=st.session_state.get("analysis_model") or default,
            label_visibility="collapsed",
        )
        st.caption("Ollama models unavailable; using the entered/default model.")
        return

    current = st.session_state.get("analysis_model") or default
    index = models.index(current) if current in models else (
        models.index(default) if default in models else 0
    )
    st.session_state["analysis_model"] = st.selectbox(
        "Ollama model",
        options=models,
        index=index,
        label_visibility="collapsed",
    )


def render_sidebar_footer() -> None:
    """Common sidebar block shown on every page (below the nav menu)."""

    with st.sidebar:
        st.divider()
        st.caption("API endpoint")
        st.code(API_BASE_URL, language=None)
        health, err = api_get("/health")
        if err:
            st.error("Backend offline", icon="🔴")
        else:
            device = (health or {}).get("device") or {}
            resolved = device.get("resolved") or device.get("device") or "?"
            st.success(f"Backend online · {resolved}", icon="🟢")
        render_model_selector()
        if st.button("Refresh", use_container_width=True):
            st.rerun()
        st.caption("Set `API_BASE_URL` to point at another backend.")


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_overview() -> None:
    st.title("🛡️ Security Analyst Copilot")
    st.caption("Offline, local-first log analysis & incident response.")

    health, health_err = api_get("/health")
    if health_err:
        st.error(health_err, icon="🔴")
        st.info("Start the backend, then hit **Refresh** in the sidebar.")
        return

    cols = st.columns(3)
    status_val = str(health.get("status", "unknown"))
    cols[0].metric("Status", status_val.upper())
    cols[1].metric("Version", str(health.get("version", "—")))

    device = health.get("device") or {}
    resolved = device.get("resolved") or device.get("device") or "unknown"
    gpu = device.get("gpu_available")
    cols[2].metric("Compute", str(resolved).upper(), "GPU" if gpu else "CPU only")

    st.divider()

    left, right = st.columns(2)
    logs, _ = api_get("/api/v1/logs", params={"limit": 1000, "offset": 0})
    incidents, _ = api_get("/api/v1/incidents")
    with left:
        st.metric("Normalized log records", len(logs) if isinstance(logs, list) else 0)
    with right:
        st.metric("Detected incidents", len(incidents) if isinstance(incidents, list) else 0)

    with st.expander("Compute device details"):
        st.json(device)


def page_ingest() -> None:
    st.title("Ingest logs")
    st.write(
        "Scan a directory of raw logs and load them into DuckDB. Leave the field "
        "blank to use the server's configured `SA_LOG_DIR`."
    )

    with st.form("ingest_form"):
        directory = st.text_input(
            "Directory to ingest (optional)",
            value="",
            placeholder="/app/data  (defaults to server SA_LOG_DIR if blank)",
        )
        submitted = st.form_submit_button("Run ingestion", type="primary")

    if submitted:
        payload: dict[str, Any] = {}
        if directory.strip():
            payload["directory"] = directory.strip()
        with st.spinner("Running ingestion..."):
            result, ingest_err = api_post("/api/v1/ingest", payload)
        if ingest_err:
            st.error(ingest_err)
        else:
            st.success("Ingestion complete.", icon="✅")
            c1, c2 = st.columns(2)
            c1.metric("Files scanned", result.get("files_scanned", 0))
            c2.metric("Records ingested", result.get("records_ingested", 0))
            by_type = result.get("by_type") or {}
            if by_type:
                st.write("Records by type")
                st.dataframe(
                    pd.DataFrame(
                        {"Type": list(by_type.keys()), "Records": list(by_type.values())}
                    ),
                    hide_index=True,
                    use_container_width=True,
                )


def page_logs() -> None:
    st.title("Normalized logs")

    limit = st.slider("Max rows to fetch", min_value=10, max_value=1000, value=100, step=10)

    logs, logs_err = api_get("/api/v1/logs", params={"limit": limit, "offset": 0})
    if logs_err:
        st.error(logs_err)
    elif not logs:
        st.info("No logs found yet. Run an ingestion to populate the database.")
    else:
        df = pd.DataFrame(logs)
        st.caption(f"Showing {len(df)} row(s).")
        st.dataframe(df, use_container_width=True, hide_index=True)


def _render_incident(incident: dict[str, Any], device: str | None = None) -> None:
    label = incident.get("cluster_label")
    count = incident.get("count", 0)
    is_noise = incident.get("is_noise", False)
    description = incident.get("description") or "(no description)"

    # Prefer this session's fresh analysis; fall back to the persisted analysis
    # the API re-attaches on GET so a reload keeps full context.
    analyses: dict[int, dict] = st.session_state.setdefault("analyses", {})
    bundle = analyses.get(label) or incident.get("analysis") or {}
    report = bundle.get("report") or {}
    indicators = bundle.get("indicators") or {}
    attack_type = bundle.get("attack_type")

    tag = "Outliers" if is_noise else f"Cluster {label}"
    title = report.get("title")
    header = f"{tag} · {count} window(s)"
    if title:
        header += f" — {title}"

    with st.expander(header, expanded=not is_noise):
        st.write(description)

        if bundle:
            sev = report.get("severity")
            conf = report.get("confidence")
            meta_cols = st.columns([1, 1, 1, 2])
            with meta_cols[0]:
                st.markdown("**Severity**")
                st.markdown(severity_badge(sev), unsafe_allow_html=True)
            with meta_cols[1]:
                st.markdown("**Attack type**")
                st.markdown(attack_type_badge(attack_type), unsafe_allow_html=True)
            with meta_cols[2]:
                conf_txt = (
                    f"{float(conf) * 100:.0f}%"
                    if isinstance(conf, (int, float))
                    else "—"
                )
                st.metric("Confidence", conf_txt)
            with meta_cols[3]:
                model_used = (bundle.get("llm_analysis_metadata") or {}).get("model")
                if model_used:
                    st.caption(f"Model: `{model_used}`")
                fp = report.get("false_positive_likelihood")
                if fp:
                    st.caption(f"False-positive likelihood: **{fp}**")

            summary = report.get("summary")
            if summary:
                st.markdown("**Summary**")
                st.write(summary)

            techniques = report.get("mitre_attack") or []
            if techniques:
                st.markdown("**MITRE ATT&CK**")
                st.markdown(mitre_chips(techniques), unsafe_allow_html=True)

            render_ioc_panel(indicators)
            render_attack_path(report.get("attack_chain") or [])
            render_remediation(report.get("remediation") or {})

            fp_rationale = report.get("false_positive_rationale")
            if fp_rationale:
                st.caption(f"_False-positive rationale: {fp_rationale}_")

        members = incident.get("members") or []
        if members:
            st.markdown("**Member anomalies**")
            st.dataframe(
                pd.DataFrame(members),
                use_container_width=True,
                hide_index=True,
            )

        action_cols = st.columns(2)
        with action_cols[0]:
            analyze_label = "Re-analyze with LLM" if bundle else "Analyze with local LLM"
            if st.button(analyze_label, key=f"analyze_{label}"):
                chosen_model = st.session_state.get("analysis_model")
                data, err = run_analyze_with_progress(label, chosen_model, device)
                if err:
                    st.error(err)
                else:
                    analyses[label] = data
                    st.success("Analysis complete.", icon="✅")
                    st.rerun()
        with action_cols[1]:
            if bundle:
                if st.button("Generate PDF report", key=f"pdf_btn_{label}"):
                    with st.spinner("Rendering PDF..."):
                        pdf, pdf_err = api_get_bytes(f"/api/v1/export-report/{label}")
                    if pdf_err:
                        st.error(pdf_err)
                    else:
                        st.download_button(
                            "Download PDF report",
                            data=pdf,
                            file_name=f"incident_cluster_{label}.pdf",
                            mime="application/pdf",
                            key=f"pdf_dl_{label}",
                        )
            else:
                st.caption("Analyze first to enable PDF export.")


def page_incidents() -> None:
    st.title("Incidents")
    st.caption("Anomalous log windows grouped into attack patterns.")

    health, _ = api_get("/health")
    device = ((health or {}).get("device") or {}).get("resolved")

    top = st.columns([1, 3])
    with top[0]:
        if st.button("Run clustering", type="primary"):
            with st.spinner("Detecting anomalies and clustering..."):
                _, err = api_post("/api/v1/cluster", {})
            if err:
                st.error(err)
            else:
                st.success("Clustering complete.", icon="✅")
                st.rerun()

    incidents, inc_err = api_get("/api/v1/incidents")
    if inc_err:
        st.error(inc_err)
    elif not incidents:
        st.info("No incidents yet. Run clustering above to detect attack patterns.")
    else:
        for incident in incidents:
            _render_incident(incident, device=device)


# --------------------------------------------------------------------------- #
# App shell
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Security Analyst Copilot",
    page_icon="🛡️",
    layout="wide",
)
inject_css()

pages = [
    st.Page(page_overview, title="Overview", icon=":material/dashboard:"),
    st.Page(page_ingest, title="Ingest", icon=":material/upload_file:"),
    st.Page(page_logs, title="Logs", icon=":material/list_alt:"),
    st.Page(page_incidents, title="Incidents", icon=":material/security:"),
]
nav = st.navigation(pages, position="sidebar")
render_sidebar_footer()
nav.run()
