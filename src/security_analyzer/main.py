"""FastAPI application entry point.

Sets up the app instance, initializes the DuckDB schema on startup, resolves the
compute device (CPU/GPU), and wires the API routers.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from security_analyzer import __version__
from security_analyzer.api.v1.routes import api_router
from security_analyzer.config import get_settings
from security_analyzer.database import init_db
from security_analyzer.schemas import HealthResponse
from security_analyzer.utils.hardware import detect_device
from security_analyzer.utils.logging_config import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    init_db(settings)
    device = detect_device(settings)
    app.state.device = device
    logger.info(
        "Startup complete: device=%s (%s)", device.resolved, device.detail
    )
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        device = getattr(app.state, "device", None) or detect_device(settings)
        return HealthResponse(
            app_name=settings.app_name,
            version=__version__,
            device=device.as_dict(),
        )

    app.include_router(api_router)
    return app


app = create_app()


def run() -> None:
    """Console-script entry point: run the dev server."""

    import uvicorn

    uvicorn.run(
        "security_analyzer.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    run()
