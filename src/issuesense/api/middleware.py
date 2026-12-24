"""ASGI guard: request IDs, host allow-list, body limit, CORS and headers."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Iterable

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from issuesense.api.errors import SECURITY_HEADERS, STATUS_FOR_CODE
from issuesense.contracts import ErrorCode

MAX_BODY_BYTES = 200 * 1024
ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost"})
ALLOWED_ORIGINS = frozenset({"http://127.0.0.1:5183", "http://localhost:5183"})
CORS_ALLOW_METHODS = "GET, POST"
CORS_ALLOW_HEADERS = "Content-Type"


def _host_name(host_header: str) -> str | None:
    value = host_header.strip().lower()
    if not value:
        return None
    if value.startswith("["):
        return None  # IPv6 is not one of the two accepted names
    if ":" in value:
        host, _separator, port = value.partition(":")
        if not port.isdigit():
            return None
        return host
    return value


class ApiGuardMiddleware:
    """Enforce local-only access and safe headers before any parsing happens."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        allowed_hosts: Iterable[str] = ALLOWED_HOSTS,
        max_body_bytes: int = MAX_BODY_BYTES,
    ) -> None:
        self.app = app
        self._allowed_hosts = frozenset(host.lower() for host in allowed_hosts)
        self._max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":  # pragma: no cover - only HTTP is served
            await self.app(scope, receive, send)
            return

        request_id = uuid.uuid4().hex
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        headers = Headers(scope=scope)
        method = scope.get("method", "GET").upper()

        origin = headers.get("origin")
        cors_allowed = origin in ALLOWED_ORIGINS
        response_started = False

        async def send_with_headers(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                mutable = MutableHeaders(scope=message)
                mutable["X-Request-ID"] = request_id
                for name, value in SECURITY_HEADERS.items():
                    mutable[name] = value
                if cors_allowed and origin is not None:
                    mutable["Access-Control-Allow-Origin"] = origin
                    mutable["Vary"] = "Origin"
            await send(message)

        async def reject(status: int, code: ErrorCode, message: str) -> None:
            body = json.dumps(
                {
                    "api_version": "v1",
                    "error": {
                        "code": code.value,
                        "message": message,
                        "request_id": request_id,
                    },
                }
            ).encode("utf-8")
            await send_with_headers(
                {
                    "type": "http.response.start",
                    "status": status,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode("ascii")),
                    ],
                }
            )
            await send_with_headers({"type": "http.response.body", "body": body})

        host = _host_name(headers.get("host", ""))
        if host not in self._allowed_hosts:
            await reject(
                STATUS_FOR_CODE[ErrorCode.INVALID_REQUEST],
                ErrorCode.INVALID_REQUEST,
                "The Host header is not allowed.",
            )
            return

        # Local development browser preflight. Disallowed origins get no CORS
        # headers and fall through to the normal route handling.
        if (
            method == "OPTIONS"
            and headers.get("access-control-request-method") is not None
            and cors_allowed
        ):
            await send_with_headers(
                {
                    "type": "http.response.start",
                    "status": 204,
                    "headers": [
                        (b"access-control-allow-methods", CORS_ALLOW_METHODS.encode()),
                        (b"access-control-allow-headers", CORS_ALLOW_HEADERS.encode()),
                        (b"access-control-max-age", b"600"),
                        (b"content-length", b"0"),
                    ],
                }
            )
            await send_with_headers({"type": "http.response.body", "body": b""})
            return

        content_length = headers.get("content-length")
        if content_length is not None:
            try:
                declared = int(content_length)
            except ValueError:
                await reject(
                    STATUS_FOR_CODE[ErrorCode.INVALID_REQUEST],
                    ErrorCode.INVALID_REQUEST,
                    "The Content-Length header is invalid.",
                )
                return
            if declared < 0:
                await reject(
                    STATUS_FOR_CODE[ErrorCode.INVALID_REQUEST],
                    ErrorCode.INVALID_REQUEST,
                    "The Content-Length header is invalid.",
                )
                return
            if declared > self._max_body_bytes:
                await reject(
                    STATUS_FOR_CODE[ErrorCode.QUERY_TOO_LONG],
                    ErrorCode.QUERY_TOO_LONG,
                    "The request body is too large.",
                )
                return

        body_chunks: list[bytes] = []
        size = 0
        more = True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > self._max_body_bytes:
                await reject(
                    STATUS_FOR_CODE[ErrorCode.QUERY_TOO_LONG],
                    ErrorCode.QUERY_TOO_LONG,
                    "The request body is too large.",
                )
                return
            body_chunks.append(chunk)
            more = bool(message.get("more_body", False))
        body = b"".join(body_chunks)

        replayed = False

        async def replay_receive() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        response_finished = False

        async def tracked_send(message: Message) -> None:
            nonlocal response_finished
            await send_with_headers(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                response_finished = True

        try:
            await self.app(scope, replay_receive, tracked_send)
        except Exception as exc:
            if response_started:
                return
            logging.getLogger("issuesense.api").error(
                "request failed request_id=%s error_type=%s",
                request_id,
                type(exc).__name__,
            )
            await reject(
                STATUS_FOR_CODE[ErrorCode.INTERNAL_ERROR],
                ErrorCode.INTERNAL_ERROR,
                "The server could not complete the request.",
            )
