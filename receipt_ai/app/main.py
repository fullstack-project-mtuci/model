from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .api import routes, schemas
from .api.deps import get_receipt_service
from .core.config import get_settings
from .core.logging import configure_logging
from .services.exceptions import ReceiptProcessingError

settings = get_settings()
configure_logging(settings.log_level)


@asynccontextmanager
async def lifespan(app: FastAPI):
    service = get_receipt_service()
    if settings.load_model_on_startup:
        service.load_model()
    yield


app = FastAPI(
    title="Receipt AI Service",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(routes.router, prefix="/api/v1")


@app.exception_handler(ReceiptProcessingError)
async def receipt_processing_error_handler(request: Request, exc: ReceiptProcessingError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, **exc.payload},
    )


@app.get("/health", response_model=schemas.HealthResponse)
def health() -> schemas.HealthResponse:
    service = get_receipt_service()
    health_status = "ok" if service.model_loaded else "degraded"
    return schemas.HealthResponse(
        status=health_status,
        model_loaded=service.model_loaded,
        model_name=settings.model_name,
        environment=settings.environment,
    )