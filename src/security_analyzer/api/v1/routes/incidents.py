"""Incidents endpoint (stub).

Milestone 5 will surface LLM-enriched incidents here. For now it returns an empty
list so the route contract exists and the frontend/report layers can be built
against it.
"""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["incidents"])


@router.get("/incidents")
def list_incidents() -> list[dict]:
    """Return clustered, LLM-enriched incidents (not yet implemented)."""

    return []
