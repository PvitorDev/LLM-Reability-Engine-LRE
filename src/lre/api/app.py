from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.middleware.cors import CORSMiddleware

from lre.api.middleware import BearerMiddleware, RequestSizeLimitMiddleware
from lre.api.schemas import ApiGenerateRequest
from lre.config.settings import LRESettings, get_settings
from lre.core.engine import ReliabilityEngine
from lre.core.exceptions import LREError
from lre.core.logging import configure_logging
from lre.core.models import GenerateResponse
from lre.providers import ProviderAdapter, create_providers

logger = logging.getLogger(__name__)


def create_app(
    settings: LRESettings | None = None,
    *,
    provider_factory: (
        Callable[[LRESettings], dict[str, ProviderAdapter]] | None
    ) = None,
) -> FastAPI:
    configured = settings or get_settings()
    providers_for_settings = provider_factory or create_providers

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        configure_logging(configured)
        providers = providers_for_settings(configured)
        engine = ReliabilityEngine(providers)
        application.state.lre_settings = configured
        application.state.lre_engine = engine
        application.state.lre_request_semaphore = asyncio.Semaphore(
            configured.max_concurrent_requests
        )
        try:
            yield
        finally:
            await engine.aclose()

    application = FastAPI(
        title=configured.app_name,
        debug=False,
        lifespan=lifespan,
    )

    @application.exception_handler(LREError)
    async def handle_lre_error(_request: Request, exc: LREError) -> JSONResponse:
        logger.warning("api.request_failed error_type=%s", type(exc).__name__)
        return JSONResponse(
            status_code=502,
            content={"detail": "The generation request could not be completed."},
        )

    @application.exception_handler(RequestValidationError)
    async def handle_invalid_request(
        _request: Request,
        _exc: RequestValidationError,
    ) -> JSONResponse:
        logger.warning("api.request_rejected error_type=request_validation")
        return JSONResponse(
            status_code=422,
            content={"detail": "Invalid request"},
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_error(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.error("api.internal_error error_type=%s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    @application.get("/health")
    async def health(
        request: Request,
    ) -> dict[str, str]:
        settings_for_health = _settings_for_request(request)
        return {
            "status": "ok",
            "app_name": settings_for_health.app_name,
            "environment": settings_for_health.environment,
        }

    @application.post("/generate", response_model=GenerateResponse)
    async def generate(
        body: ApiGenerateRequest,
        request: Request,
    ) -> GenerateResponse:
        settings_for_generation = _settings_for_request(request)
        engine = _engine_for_request(request)
        semaphore = _semaphore_for_request(request)
        async with semaphore:
            return await engine.generate(body.resolve(settings_for_generation))

    @application.post(
        "/generate/stream",
        response_class=StreamingResponse,
        responses={
            200: {
                "content": {
                    "text/event-stream": {
                        "schema": {"type": "string"},
                    }
                },
                "description": "Server-sent generation events",
            }
        },
    )
    async def generate_stream(
        body: ApiGenerateRequest,
        request: Request,
    ) -> StreamingResponse:
        settings_for_streaming = _settings_for_request(request)
        engine = _engine_for_request(request)
        semaphore = _semaphore_for_request(request)

        resolved = body.resolve(settings_for_streaming)

        async def events() -> AsyncIterator[str]:
            async with semaphore:
                try:
                    async for event in engine.generate_stream(resolved):
                        yield (
                            f"event: {event.event_type}\n"
                            f"data: {event.model_dump_json(exclude_none=True)}\n\n"
                        )
                except LREError as exc:
                    logger.warning(
                        "api.stream_failed error_type=%s",
                        type(exc).__name__,
                    )
                    yield (
                        "event: error\n"
                        f'data: {json.dumps({"detail": "Generation failed"})}\n\n'
                    )
                except Exception as exc:
                    logger.error("api.stream_failed error_type=%s", type(exc).__name__)
                    yield (
                        "event: error\n"
                        f'data: {json.dumps({"detail": "Generation failed"})}\n\n'
                    )

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    application.add_middleware(
        RequestSizeLimitMiddleware,
        max_body_bytes=configured.max_request_bytes,
    )
    if configured.api_auth_token is not None:
        application.add_middleware(
            BearerMiddleware, token=configured.api_auth_token.get_secret_value()
        )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(configured.cors_allowed_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
        allow_credentials=False,
        max_age=600,
    )

    return application


def _settings_for_request(request: Request) -> LRESettings:
    settings = getattr(request.app.state, "lre_settings", None)
    if not isinstance(settings, LRESettings):
        raise HTTPException(status_code=503, detail="Service unavailable")
    return settings


def _engine_for_request(request: Request) -> ReliabilityEngine:
    engine = getattr(request.app.state, "lre_engine", None)
    if not isinstance(engine, ReliabilityEngine):
        raise HTTPException(status_code=503, detail="Service unavailable")
    return engine


def _semaphore_for_request(request: Request) -> asyncio.Semaphore:
    semaphore = getattr(request.app.state, "lre_request_semaphore", None)
    if not isinstance(semaphore, asyncio.Semaphore):
        raise HTTPException(status_code=503, detail="Service unavailable")
    return semaphore


app = create_app()
