"""Authenticate and size-limit uploads *before* the body is read.

FastAPI parses a multipart body (spooling files to disk) before it runs any
dependency, so ``Depends(get_current_user)`` alone would let an anonymous
caller make the server receive and store an arbitrarily large upload before
being told 401. The handler's size check also only ran after that parse.

This ASGI middleware sits in front of ``POST /api/v1/jobs/upload`` and:
  1. resolves the session cookie first and answers 401 without reading the body;
  2. rejects a declared ``Content-Length`` above the limit (413) up front;
  3. counts bytes as they arrive and aborts with 413 once the limit is passed
     (covers chunked uploads with no Content-Length).
"""

from __future__ import annotations

import json
import uuid

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from infrastructure.config import default_infra_config as cfg

UPLOAD_PATH = "/api/v1/jobs/upload"
# Room for multipart boundaries and the small form fields around the file.
_MULTIPART_OVERHEAD = 1024 * 1024


class _BodyTooLarge(Exception):
    pass


async def _send_json(send: Send, status: int, message: str, code: str) -> None:
    body = json.dumps({"error": {"code": code, "message": message,
                                 "request_id": str(uuid.uuid4())}}).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode()),
                            (b"connection", b"close")]})
    await send({"type": "http.response.body", "body": body})


class UploadGuardMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != UPLOAD_PATH
        ):
            await self.app(scope, receive, send)
            return

        auth = scope["app"].state.auth
        request = Request(scope)
        token = request.cookies.get(auth.sessions.policy.cookie_name)
        user = await run_in_threadpool(auth.resolve, token) if token else None
        if user is None:
            await _send_json(send, 401, "Sign in to continue.", "http_error")
            return

        limit = max(1, cfg.API_MAX_UPLOAD_SIZE_MB) * 1024 * 1024 + _MULTIPART_OVERHEAD
        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                if int(declared) > limit:
                    await _send_json(send, 413, self._too_large(), "http_error")
                    return
            except ValueError:
                await _send_json(send, 400, "Invalid Content-Length.", "http_error")
                return

        received = 0
        exceeded = False
        started = False

        async def counting_receive() -> Message:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    exceeded = True
                    raise _BodyTooLarge()
            return message

        async def guarded_send(message: Message) -> None:
            # Whatever the app answers after the limit tripped (FastAPI turns
            # body-parse errors into 400), the client gets a 413 instead.
            nonlocal started
            if exceeded:
                if message["type"] == "http.response.start" and not started:
                    started = True
                    await _send_json(send, 413, self._too_large(), "http_error")
                return
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, guarded_send)
        except _BodyTooLarge:
            if not started:
                await _send_json(send, 413, self._too_large(), "http_error")

    @staticmethod
    def _too_large() -> str:
        return f"Upload exceeds the configured {cfg.API_MAX_UPLOAD_SIZE_MB} MB limit."
