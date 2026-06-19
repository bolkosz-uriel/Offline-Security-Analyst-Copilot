"""Streamlit dashboard for the Offline Security Analyst Copilot.

Talks to the FastAPI backend over HTTP. The API base URL is configured via the
``API_BASE_URL`` environment variable (default ``http://127.0.0.1:8000``), which
docker-compose sets to ``http://api:8000``.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = 30  # seconds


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


def api_post(path: str, payload: dict[str, Any]) -> tuple[Any, str | None]:
    """POST JSON to an endpoint. Returns ``(data, error)``; one is always None."""

    try:
        resp = requests.post(_url(path), json=payload, timeout=REQUEST_TIMEOUT)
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


# --------------------------------------------------------------------------- #
# Page layout
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Security Analyst Copilot",
    page_icon=None,
    layout="wide",
)

st.title("Offline Security Analyst Copilot")
st.caption(f"Connected to API: `{API_BASE_URL}`")

with st.sidebar:
    st.header("Settings")
    st.write("API base URL")
    st.code(API_BASE_URL, language=None)
    st.caption("Set the `API_BASE_URL` environment variable to change this.")
    if st.button("Refresh all", use_container_width=True):
        st.rerun()


# --------------------------------------------------------------------------- #
# Health
# --------------------------------------------------------------------------- #
st.subheader("System health")

health, health_err = api_get("/health")
if health_err:
    st.error(health_err)
else:
    cols = st.columns(4)
    cols[0].metric("Status", str(health.get("status", "unknown")))
    cols[1].metric("App", str(health.get("app_name", "—")))
    cols[2].metric("Version", str(health.get("version", "—")))

    device = health.get("device") or {}
    resolved = device.get("resolved") or device.get("device") or "unknown"
    cols[3].metric("Compute device", str(resolved))

    with st.expander("Device details"):
        st.json(device)

st.divider()


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #
st.subheader("Ingest logs")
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
    submitted = st.form_submit_button("Run ingestion")

if submitted:
    payload: dict[str, Any] = {}
    if directory.strip():
        payload["directory"] = directory.strip()
    with st.spinner("Running ingestion..."):
        result, ingest_err = api_post("/api/v1/ingest", payload)
    if ingest_err:
        st.error(ingest_err)
    else:
        st.success("Ingestion complete.")
        c1, c2 = st.columns(2)
        c1.metric("Files scanned", result.get("files_scanned", 0))
        c2.metric("Records ingested", result.get("records_ingested", 0))
        by_type = result.get("by_type") or {}
        if by_type:
            st.write("Records by type")
            st.bar_chart(pd.Series(by_type, name="records"))

st.divider()


# --------------------------------------------------------------------------- #
# Normalized logs
# --------------------------------------------------------------------------- #
st.subheader("Normalized logs")

limit = st.slider("Max rows to fetch", min_value=10, max_value=1000, value=100, step=10)

logs, logs_err = api_get("/api/v1/logs", params={"limit": limit, "offset": 0})
if logs_err:
    st.error(logs_err)
elif not logs:
    st.info("No logs found yet. Run an ingestion above to populate the database.")
else:
    df = pd.DataFrame(logs)
    st.caption(f"Showing {len(df)} row(s).")
    st.dataframe(df, use_container_width=True, hide_index=True)

st.divider()


# --------------------------------------------------------------------------- #
# Incidents
# --------------------------------------------------------------------------- #
st.subheader("Incidents")

incidents, inc_err = api_get("/api/v1/incidents")
if inc_err:
    st.error(inc_err)
elif not incidents:
    st.info(
        "No incidents yet. Incident clustering and LLM enrichment arrive in a "
        "later milestone."
    )
else:
    st.dataframe(pd.DataFrame(incidents), use_container_width=True, hide_index=True)
