"""Contract error responses for the local API.

Messages are static strings. Request input (above all the query text) is
never interpolated into an error answer or a log record.
"""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse

from issuesense.contracts import API_VERSION, ErrorCode, ErrorResponse, IndexStatus

ERROR_MESSAGES: dict[ErrorCode, str] = {
    ErrorCode.INVALID_REQUEST: "The request is invalid.",
    ErrorCode.EMPTY_QUERY: "Enter a problem or error message before searching.",
    ErrorCode.QUERY_TOO_LONG: "The query is too long. The limit is 20000 characters.",
    ErrorCode.REPOSITORY_NOT_FOUND: "The requested repository is not stored.",
    ErrorCode.ISSUE_NOT_FOUND: "The requested issue was not found.",
    ErrorCode.INDEX_MISSING: "The search index for the requested repository is missing.",
    ErrorCode.INDEX_INCOMPATIBLE: (
        "The search index does not match the stored data and must be rebuilt."
    ),
    ErrorCode.INDEX_LOADING: "The search index is still loading. Try again shortly.",
    ErrorCode.MODEL_MISSING: "The retrieval model requested by this search is not available.",
    ErrorCode.DATABASE_UNAVAILABLE: "The local database is unavailable. Start it and try again.",
    ErrorCode.INTERNAL_ERROR: "The server could not complete the request.",
}

STATUS_FOR_CODE: dict[ErrorCode, int] = {
    ErrorCode.INVALID_REQUEST: 422,
    ErrorCode.EMPTY_QUERY: 422,
    ErrorCode.QUERY_TOO_LONG: 413,
    ErrorCode.REPOSITORY_NOT_FOUND: 404,
    ErrorCode.ISSUE_NOT_FOUND: 404,
    ErrorCode.INDEX_MISSING: 503,
    ErrorCode.INDEX_INCOMPATIBLE: 503,
    ErrorCode.INDEX_LOADING: 503,
    ErrorCode.MODEL_MISSING: 503,
    ErrorCode.DATABASE_UNAVAILABLE: 503,
    ErrorCode.INTERNAL_ERROR: 500,
}

CODE_FOR_INDEX_STATUS: dict[IndexStatus, ErrorCode] = {
    IndexStatus.MISSING: ErrorCode.INDEX_MISSING,
    IndexStatus.INCOMPATIBLE: ErrorCode.INDEX_INCOMPATIBLE,
    IndexStatus.LOADING: ErrorCode.INDEX_LOADING,
    IndexStatus.MODEL_MISSING: ErrorCode.MODEL_MISSING,
}

SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": (
        "default-src 'self'; base-uri 'none'; object-src 'none'; frame-ancestors 'none'; "
        "form-action 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "font-src 'self'; connect-src 'self'"
    ),
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
}


class ApiError(Exception):
    """An expected API failure carrying only a public code and static message."""

    def __init__(self, code: ErrorCode, message: str | None = None) -> None:
        self.code = code
        self.message = message if message is not None else ERROR_MESSAGES[code]
        self.status = STATUS_FOR_CODE[code]
        super().__init__(self.message)


def request_id_of(request: Request) -> str:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) and value else "unknown"


def error_payload(code: ErrorCode, message: str, request_id: str) -> dict[str, object]:
    response = ErrorResponse.model_validate(
        {"error": {"code": code.value, "message": message, "request_id": request_id}}
    )
    return response.model_dump(mode="json")


def error_response(code: ErrorCode, message: str, request_id: str) -> JSONResponse:
    return JSONResponse(
        status_code=STATUS_FOR_CODE[code],
        content={
            "api_version": API_VERSION,
            "error": {"code": code.value, "message": message, "request_id": request_id},
        },
    )
