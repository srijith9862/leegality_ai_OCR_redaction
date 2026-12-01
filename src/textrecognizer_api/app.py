"""FastAPI service: handles HTTP, upload limits and responses only.

All image work is done by the ``textrecognizer`` engine. Images and recognised text
are never logged.
"""

from __future__ import annotations

import base64
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from anyio import CapacityLimiter, to_thread
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from textrecognizer import (
    ImageError,
    ImageTooLargeError,
    OCREngine,
    decode_png,
    encode_png,
)
from textrecognizer.image_io import DEFAULT_MAX_PIXELS

DEFAULT_MODELS = Path(__file__).resolve().parents[2] / "models"
# Multipart requests contain a little extra data around the file itself.
MULTIPART_ALLOWANCE = 64 * 1024


def _models_from_environment() -> Path:
    return Path(os.environ.get("TEXTRECOGNIZER_MODELS") or DEFAULT_MODELS)


@dataclass(frozen=True)
class ApiSettings:
    models: Path = field(default_factory=_models_from_environment)
    max_upload_bytes: int = 20 * 1024 * 1024
    max_pixels: int = DEFAULT_MAX_PIXELS
    # One at a time by default, because one image can already use several CPU threads.
    max_concurrent: int = 1
    max_waiting: int = 8


class Word(BaseModel):
    word: str
    bounding_box: Annotated[
        list[int],
        Field(min_length=4, max_length=4, description="top, left, bottom, right, in pixels"),
    ]


class ProcessResponse(BaseModel):
    words: list[Word]
    warnings: list[str]
    redacted_image_base64: str = Field(description="the redacted PNG, encoded as base64")


class HealthResponse(BaseModel):
    status: str


class ErrorResponse(BaseModel):
    detail: str


class BodyLimitMiddleware:
    """Stop uploads that are too large while they are still arriving.

    The Content-Length header is checked first. It can be missing or wrong, so the
    data that actually arrives is counted too.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.max_bytes:
            response = JSONResponse({"detail": "the upload is too large"}, status_code=413)
            await response(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise HTTPException(413, "the upload is too large")
            return message

        await self.app(scope, limited_receive, send)


def create_app(settings: ApiSettings | None = None, engine: OCREngine | None = None) -> FastAPI:
    """Create the app. Tests can pass an engine; otherwise it loads once at startup."""
    settings = settings or ApiSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.engine = engine or await to_thread.run_sync(
            OCREngine.from_pretrained, settings.models
        )
        app.state.limiter = CapacityLimiter(settings.max_concurrent)
        app.state.active = 0  # requests being processed or waiting
        yield
        app.state.engine = None

    app = FastAPI(
        title="Text Recognizer",
        description="Read the text in a PNG and return a copy with the text removed.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        BodyLimitMiddleware, max_bytes=settings.max_upload_bytes + MULTIPART_ALLOWANCE
    )

    def process_bytes(data: bytes) -> ProcessResponse:
        result = app.state.engine.process(decode_png(data, settings.max_pixels))
        return ProcessResponse(
            words=[Word.model_validate(word) for word in result.words_as_dicts()],
            warnings=result.warnings,
            redacted_image_base64=base64.b64encode(encode_png(result.redacted_image)).decode(),
        )

    @app.get("/health", responses={503: {"model": ErrorResponse}})
    async def health(request: Request) -> HealthResponse:
        """Report whether the models are loaded."""
        if getattr(request.app.state, "engine", None) is None:
            raise HTTPException(503, "the models are not loaded")
        return HealthResponse(status="ready")

    @app.post(
        "/v1/process",
        responses={
            400: {"model": ErrorResponse, "description": "Invalid PNG or malformed upload"},
            413: {"model": ErrorResponse, "description": "File or image dimensions too large"},
            503: {"model": ErrorResponse, "description": "Server busy; try again shortly"},
        },
    )
    async def process(
        request: Request,
        image: Annotated[UploadFile, File(description="PNG image")],
    ) -> ProcessResponse:
        """Return the words, their boxes, any warnings and the redacted image."""
        if image.size is not None and image.size > settings.max_upload_bytes:
            raise HTTPException(413, "the upload is too large")
        state = request.app.state
        if state.active >= settings.max_concurrent + settings.max_waiting:
            raise HTTPException(
                503, "the server is busy; try again shortly", headers={"Retry-After": "5"}
            )
        state.active += 1
        try:
            data = await image.read()
            # Use a worker thread, so health checks can still respond.
            return await to_thread.run_sync(process_bytes, data, limiter=state.limiter)
        except ImageTooLargeError as error:
            raise HTTPException(413, str(error)) from error
        except ImageError as error:
            raise HTTPException(400, str(error)) from error
        finally:
            state.active -= 1

    return app
