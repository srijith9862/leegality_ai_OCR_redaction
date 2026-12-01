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

import anyio
from anyio import CapacityLimiter, to_thread
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from textrecognizer import (
    EngineSettings,
    ImageError,
    ImageTooLargeError,
    OCREngine,
    decode_png,
    encode_png,
)

DEFAULT_MODELS = Path(__file__).resolve().parents[2] / "models"
PROCESS_PATH = "/v1/process"
VERSION = "1.3.0"
# Multipart requests contain a little extra data around the file itself.
MULTIPART_ALLOWANCE = 64 * 1024


def _models_from_environment() -> Path:
    return Path(os.environ.get("TEXTRECOGNIZER_MODELS") or DEFAULT_MODELS)


@dataclass(frozen=True)
class ApiSettings:
    models: Path = field(default_factory=_models_from_environment)
    max_upload_bytes: int = 20 * 1024 * 1024
    # About 25 megapixels: an A4 page scanned at 300 dpi is about 8.7. Larger images
    # take much longer, and the API processes one image at a time.
    max_pixels: int = 25_000_000
    # One at a time by default, because one image can already use several CPU threads.
    max_concurrent: int = 1
    max_waiting: int = 8
    # Uploads that stall, or take too long in total, are stopped with 408.
    receive_timeout_seconds: float = 30.0
    upload_timeout_seconds: float = 120.0
    retry_after_seconds: int = 30
    # Host names that requests may use, or None to accept any. The command-line
    # starter sets this to the local names when it listens on 127.0.0.1.
    allowed_hosts: tuple[str, ...] | None = None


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


class UploadGuardMiddleware:
    """Apply the limits before and while an upload arrives.

    * The declared size (Content-Length) is checked first. It can be missing or
      wrong, so the data that actually arrives is counted too.
    * Requests to process an image are admitted or refused (503) before their data is
      read, so a busy server does not receive uploads it cannot handle.
    * Uploads that stall or take too long are stopped (408).
    * Responses are marked as not to be cached, because they contain document text.
    """

    def __init__(self, app: ASGIApp, settings: ApiSettings) -> None:
        self.app = app
        self.settings = settings
        self.max_bytes = settings.max_upload_bytes + MULTIPART_ALLOWANCE

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_no_store(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append((b"cache-control", b"no-store"))
                message = {**message, "headers": headers}
            await send(message)

        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.max_bytes:
            await self._reply(scope, receive, send_no_store, 413, "the upload is too large")
            return

        state = scope["app"].state
        admitted = scope["method"] == "POST" and scope["path"] == PROCESS_PATH
        if admitted:
            limit = self.settings.max_concurrent + self.settings.max_waiting
            if getattr(state, "active", 0) >= limit:
                headers = {"Retry-After": str(self.settings.retry_after_seconds)}
                await self._reply(
                    scope, receive, send_no_store, 503,
                    "the server is busy; try again shortly", headers,
                )
                return
            state.active += 1  # processing or waiting; no await since the check

        received = 0
        body_complete = False
        deadline = anyio.current_time() + self.settings.upload_timeout_seconds

        async def limited_receive() -> Message:
            nonlocal received, body_complete
            if body_complete:  # later messages only report a disconnect
                return await receive()
            wait = min(
                self.settings.receive_timeout_seconds, deadline - anyio.current_time()
            )
            message: Message | None = None
            with anyio.move_on_after(max(wait, 0)):
                message = await receive()
            if message is None:
                raise HTTPException(408, "the upload took too long")
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise HTTPException(413, "the upload is too large")
                body_complete = not message.get("more_body", False)
            return message

        try:
            await self.app(scope, limited_receive, send_no_store)
        finally:
            if admitted:
                state.active -= 1

    @staticmethod
    async def _reply(scope, receive, send, status, detail, headers=None) -> None:
        response = JSONResponse({"detail": detail}, status_code=status, headers=headers)
        await response(scope, receive, send)


def create_app(settings: ApiSettings | None = None, engine: OCREngine | None = None) -> FastAPI:
    """Create the app. Tests can pass an engine; otherwise it loads once at startup."""
    settings = settings or ApiSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Threads do not busy-wait between requests, which saves CPU while idle.
        app.state.engine = engine or await to_thread.run_sync(
            OCREngine.from_pretrained, settings.models, EngineSettings(idle_spinning=False)
        )
        app.state.limiter = CapacityLimiter(settings.max_concurrent)
        app.state.active = 0  # requests being processed or waiting
        yield
        app.state.engine = None

    app = FastAPI(
        title="Text Recognizer",
        description="Read the text in a PNG and return a copy with the text removed.",
        version=VERSION,
        lifespan=lifespan,
    )
    app.add_middleware(UploadGuardMiddleware, settings=settings)
    if settings.allowed_hosts is not None:
        # Added last, so it runs first: refuses requests sent to other host names,
        # for example by a web page using DNS rebinding.
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))

    def process_bytes(data: bytes) -> bytes:
        """Do all the work, including building the JSON, outside the event loop."""
        result = app.state.engine.process(decode_png(data, settings.max_pixels))
        response = ProcessResponse(
            words=[Word.model_validate(word) for word in result.words_as_dicts()],
            warnings=result.warnings,
            redacted_image_base64=base64.b64encode(encode_png(result.redacted_image)).decode(),
        )
        return response.model_dump_json().encode("utf-8")

    @app.get("/health", responses={503: {"model": ErrorResponse}})
    async def health(request: Request) -> HealthResponse:
        """Report whether the models are loaded."""
        if getattr(request.app.state, "engine", None) is None:
            raise HTTPException(503, "the models are not loaded")
        return HealthResponse(status="ready")

    @app.post(
        PROCESS_PATH,
        response_model=ProcessResponse,
        responses={
            400: {"model": ErrorResponse, "description": "Invalid PNG"},
            408: {"model": ErrorResponse, "description": "The upload stalled or took too long"},
            413: {"model": ErrorResponse, "description": "File or image dimensions too large"},
            422: {"description": "No image field, or a malformed upload"},
            503: {"model": ErrorResponse, "description": "Server busy; try again later"},
        },
    )
    async def process(
        request: Request,
        image: Annotated[UploadFile, File(description="PNG image")],
    ) -> Response:
        """Return the words, their boxes, any warnings and the redacted image."""
        if image.size is not None and image.size > settings.max_upload_bytes:
            raise HTTPException(413, "the upload is too large")
        data = await image.read()
        try:
            async with request.app.state.limiter:
                # Skip the work if the client gave up while waiting.
                if await request.is_disconnected():
                    return Response(status_code=499)
                # A worker thread keeps health checks responsive.
                body = await to_thread.run_sync(process_bytes, data)
        except ImageTooLargeError as error:
            raise HTTPException(413, str(error)) from error
        except ImageError as error:
            raise HTTPException(400, str(error)) from error
        return Response(body, media_type="application/json")

    return app
