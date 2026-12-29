"""The HTTP application: uvicorn tarvis.main:app"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import time
import uuid

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import psycopg

from tarvis.api import auth, chat, documents, system
from tarvis.core import config
from tarvis.core.logging import setup_logging
from tarvis.db.pool import close_pool
from tarvis.db.schema import current_revision, expected_revision

log = logging.getLogger("tarvis.api")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    setup_logging()
    if current_revision() != expected_revision():
        raise RuntimeError("The database schema is not up to date. Run: python -m tarvis.cli migrate")
    yield
    close_pool()


app = FastAPI(
    title="T-arvis API",
    description="Ask questions about your own documents in English and Amharic.",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
    redoc_url=None,
)


@app.middleware("http")
async def log_requests(request: Request, call_next) -> Response:
    request_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except psycopg.OperationalError as exc:
        # Restarting, unreachable, or a query over its time limit: worth trying again.
        log.warning("database unavailable: %s", exc, extra={"request_id": request_id})
        response = JSONResponse(
            {"detail": "T-arvis is busy or restarting. Please try again in a moment."},
            status_code=503,
            headers={"Retry-After": "5"},
        )
    except Exception:
        log.exception("unhandled error", extra={"request_id": request_id, "path": request.url.path})
        response = JSONResponse(
            {"detail": f"Something went wrong on the server. Reference: {request_id}"}, status_code=500
        )
    response.headers["X-Request-ID"] = request_id
    if not request.url.path.startswith("/health/"):
        log.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": round((time.perf_counter() - started) * 1000),
                "user_id": getattr(request.state, "user_id", None),
            },
        )
    return response


# Only needed when the interface runs on another origin, as in local development.
if config.CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

v1 = APIRouter(prefix="/api/v1")
for module in (system, auth, documents, chat):
    v1.include_router(module.router)
app.include_router(v1)
app.include_router(system.probes)
