"""Route modules grouped by resource."""

from fastapi import APIRouter

from security_analyzer.api.v1.routes import incidents, ingest, logs, predict

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(ingest.router)
api_router.include_router(logs.router)
api_router.include_router(incidents.router)
api_router.include_router(predict.router)

__all__ = ["api_router"]
