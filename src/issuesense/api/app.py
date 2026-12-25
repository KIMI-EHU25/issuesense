"""FastAPI application for local IssueSense search and issue inspection."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from issuesense.api.errors import (
    CODE_FOR_INDEX_STATUS,
    ApiError,
    error_response,
    request_id_of,
)
from issuesense.api.middleware import ApiGuardMiddleware
from issuesense.config import Settings, load_settings
from issuesense.contracts import (
    API_VERSION,
    MAX_LIMIT,
    MAX_QUERY_CHARACTERS,
    SLUG_PATTERN,
    ErrorCode,
    EvidenceProvider,
    IndexReadiness,
    IndexStatus,
    IssueDetail,
    IssueEvidence,
    ReadinessResponse,
    RepositorySummary,
    Retriever,
    RetrieverName,
    RetrieverUnavailableError,
    SearchRequest,
    SearchResponse,
)
from issuesense.db import make_engine
from issuesense.retrieval.bm25 import BM25Retriever
from issuesense.services.errors import (
    MissingIssueDataError,
    UnknownIssueError,
    UnknownRepositoryError,
)
from issuesense.services.search import DefaultSearchService
from issuesense.store.issues import SqlIssueRepository

_SLUG = re.compile(SLUG_PATTERN)
_DIGITS = re.compile(r"^[0-9]+$")
_MAX_ISSUE_NUMBER = 2_147_483_647
_STATIC_DIR = Path(__file__).resolve().parent / "static"


@dataclass(frozen=True)
class AppContext:
    settings: Settings
    engine: Engine
    repository: SqlIssueRepository
    service: DefaultSearchService
    retrievers: Mapping[RetrieverName, Retriever]
    default_retriever: RetrieverName


def _context(request: Request) -> AppContext:
    return cast(AppContext, request.app.state.context)


def create_app(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
    retrievers: Mapping[RetrieverName, Retriever] | None = None,
    default_retriever: RetrieverName = RetrieverName.BM25,
    evidence_provider: EvidenceProvider | None = None,
    is_fixture: bool = False,
    static_dir: Path | None = None,
) -> FastAPI:
    """Build the local API app.

    Nothing is read from the database at construction time, so the server can
    start while the database or an index is missing and can recover later.
    """

    resolved_settings = settings if settings is not None else load_settings()
    owns_engine = engine is None
    resolved_engine = engine if engine is not None else make_engine(resolved_settings.database_url)
    repository = SqlIssueRepository(resolved_engine)

    if retrievers is None:
        resolved_retrievers: dict[RetrieverName, Retriever] = {
            RetrieverName.BM25: BM25Retriever(resolved_engine)
        }
    else:
        resolved_retrievers = dict(retrievers)
    if default_retriever not in resolved_retrievers:
        raise ValueError("The configured default retriever is not registered")
    default = resolved_retrievers[default_retriever]
    service = DefaultSearchService(
        default,
        repository,
        evidence_provider,
        fallback_retriever=resolved_retrievers.get(RetrieverName.BM25),
        named_retrievers=resolved_retrievers,
        is_fixture=is_fixture,
    )
    context = AppContext(
        settings=resolved_settings,
        engine=resolved_engine,
        repository=repository,
        service=service,
        retrievers=resolved_retrievers,
        default_retriever=default_retriever,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> Any:
        yield
        if owns_engine:
            resolved_engine.dispose()

    app = FastAPI(
        title="IssueSense local API",
        version=API_VERSION,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.context = context
    app.add_middleware(ApiGuardMiddleware)

    @app.exception_handler(ApiError)
    async def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
        return error_response(exc.code, exc.message, request_id_of(request))

    @app.exception_handler(RetrieverUnavailableError)
    async def handle_retriever_unavailable(
        request: Request, exc: RetrieverUnavailableError
    ) -> JSONResponse:
        code = CODE_FOR_INDEX_STATUS[exc.readiness.status]
        error = ApiError(code)
        return error_response(error.code, error.message, request_id_of(request))

    @app.exception_handler(UnknownRepositoryError)
    async def handle_unknown_repository(
        request: Request, _exc: UnknownRepositoryError
    ) -> JSONResponse:
        error = ApiError(_code("repository_not_found"))
        return error_response(error.code, error.message, request_id_of(request))

    @app.exception_handler(UnknownIssueError)
    async def handle_unknown_issue(request: Request, _exc: UnknownIssueError) -> JSONResponse:
        error = ApiError(_code("issue_not_found"))
        return error_response(error.code, error.message, request_id_of(request))

    @app.exception_handler(MissingIssueDataError)
    async def handle_missing_issue_data(
        request: Request, _exc: MissingIssueDataError
    ) -> JSONResponse:
        error = ApiError(_code("internal_error"))
        return error_response(error.code, error.message, request_id_of(request))

    @app.exception_handler(SQLAlchemyError)
    async def handle_database_error(request: Request, _exc: SQLAlchemyError) -> JSONResponse:
        error = ApiError(_code("database_unavailable"))
        return error_response(error.code, error.message, request_id_of(request))

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, _exc: RequestValidationError
    ) -> JSONResponse:
        error = ApiError(_code("invalid_request"))
        return error_response(error.code, error.message, request_id_of(request))

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, _exc: StarletteHTTPException) -> JSONResponse:
        # There is no separate unknown-route error code in contract v1.
        error = ApiError(
            _code("invalid_request"), "The requested endpoint or method is not available."
        )
        return error_response(error.code, error.message, request_id_of(request))

    @app.get("/api/v1/repositories", response_model=list[RepositorySummary])
    def list_repositories(request: Request) -> list[RepositorySummary]:
        return list(_context(request).repository.repositories())

    @app.post("/api/v1/search", response_model=SearchResponse)
    async def search(request: Request) -> SearchResponse:
        payload = await _read_json_object(request)
        search_request = _validate_search_request(payload)
        return await run_in_threadpool(_context(request).service.search, search_request)

    @app.get("/api/v1/issues/{owner}/{repo}/{number}", response_model=IssueDetail)
    def issue_detail(owner: str, repo: str, number: str, request: Request) -> IssueDetail:
        repository, issue_number = _issue_target(owner, repo, number)
        context = _context(request)
        detail = context.repository.get(repository, issue_number)
        if detail is not None:
            return detail
        if not _repository_exists(context, repository):
            raise ApiError(_code("repository_not_found"))
        raise ApiError(_code("issue_not_found"))

    @app.get(
        "/api/v1/issues/{owner}/{repo}/{number}/evidence",
        response_model=IssueEvidence,
    )
    def issue_evidence(owner: str, repo: str, number: str, request: Request) -> IssueEvidence:
        repository, issue_number = _issue_target(owner, repo, number)
        context = _context(request)
        detail = context.repository.get(repository, issue_number)
        if detail is None:
            if not _repository_exists(context, repository):
                raise ApiError(_code("repository_not_found"))
            raise ApiError(_code("issue_not_found"))
        return context.service.evidence_for(detail.summary.ref.node_id)

    @app.get("/health/live")
    def health_live() -> dict[str, str]:
        return {"api_version": API_VERSION, "status": "live"}

    @app.get("/health/ready", response_model=ReadinessResponse)
    def health_ready(request: Request, response: Response) -> ReadinessResponse:
        context = _context(request)
        database_ok = _database_available(context.engine)
        indexes: list[IndexReadiness] = []
        for repository_slug in context.settings.allowed_repositories:
            for retriever_name, retriever in context.retrievers.items():
                if database_ok:
                    try:
                        readiness = retriever.readiness(repository_slug)
                    except SQLAlchemyError:
                        database_ok = False
                        readiness = _unverified_readiness(retriever, repository_slug)
                    except Exception:
                        readiness = IndexReadiness(
                            repository=repository_slug,
                            retriever=retriever_name,
                            status=IndexStatus.INCOMPATIBLE,
                        )
                else:
                    readiness = _unverified_readiness(retriever, repository_slug)
                indexes.append(readiness)
        ready = database_ok and all(
            any(
                index.repository == repository and index.status is IndexStatus.READY
                for index in indexes
            )
            for repository in context.settings.allowed_repositories
        )
        if not ready:
            response.status_code = 503
        return ReadinessResponse(
            ready=ready,
            database=database_ok,
            indexes=tuple(indexes),
        )

    _install_page(app, static_dir if static_dir is not None else _STATIC_DIR)
    return app


def _code(value: str) -> ErrorCode:
    return ErrorCode(value)


def _repository_exists(context: AppContext, slug: str) -> bool:
    return any(repository.slug == slug for repository in context.repository.repositories())


def _issue_target(owner: str, repo: str, number: str) -> tuple[str, int]:
    repository = f"{owner}/{repo}"
    if _SLUG.fullmatch(repository) is None:
        raise ApiError(_code("invalid_request"))
    if _DIGITS.fullmatch(number) is None:
        raise ApiError(_code("invalid_request"), "The issue number must be a positive integer.")
    parsed = int(number)
    if parsed < 1:
        raise ApiError(_code("invalid_request"), "The issue number must be a positive integer.")
    if parsed > _MAX_ISSUE_NUMBER:
        raise ApiError(_code("issue_not_found"))
    return repository, parsed


async def _read_json_object(request: Request) -> dict[str, Any]:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type and not (content_type == "application/json" or content_type.endswith("+json")):
        raise ApiError(_code("invalid_request"), "The request body must be JSON.")
    body = await request.body()
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise ApiError(
            _code("invalid_request"), "The request body must be a valid JSON object."
        ) from None
    if not isinstance(payload, dict):
        raise ApiError(_code("invalid_request"), "The request body must be a valid JSON object.")
    return payload


def _validate_search_request(payload: dict[str, Any]) -> SearchRequest:
    allowed = {"repository", "query", "limit", "retriever"}
    if set(payload) - allowed:
        raise ApiError(_code("invalid_request"), "The request contains an unknown field.")

    repository = payload.get("repository")
    if not isinstance(repository, str) or _SLUG.fullmatch(repository) is None:
        raise ApiError(_code("invalid_request"), "The repository must be an owner/name slug.")

    query = payload.get("query")
    if not isinstance(query, str):
        raise ApiError(_code("invalid_request"), "The query must be a string.")
    if not query.strip():
        raise ApiError(_code("empty_query"))
    if len(query) > MAX_QUERY_CHARACTERS:
        raise ApiError(_code("query_too_long"))

    limit = payload.get("limit", 10)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_LIMIT:
        raise ApiError(_code("invalid_request"), "The limit must be between 1 and 50.")

    retriever_raw = payload.get("retriever")
    retriever: RetrieverName | None
    if retriever_raw is None:
        retriever = None
    elif isinstance(retriever_raw, str):
        try:
            retriever = RetrieverName(retriever_raw)
        except ValueError:
            raise ApiError(_code("invalid_request"), "The retriever name is not known.") from None
    else:
        raise ApiError(_code("invalid_request"), "The retriever name is not known.")

    try:
        return SearchRequest(
            repository=repository,
            query=query,
            limit=limit,
            retriever=retriever,
        )
    except ValidationError:
        raise ApiError(_code("invalid_request")) from None


def _database_available(engine: Engine) -> bool:
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError:
        return False


def _unverified_readiness(retriever: Retriever, repository: str) -> IndexReadiness:
    file_readiness = getattr(retriever, "file_readiness", None)
    if callable(file_readiness):
        try:
            candidate: object = file_readiness(repository)
        except Exception:
            candidate = None
        if isinstance(candidate, IndexReadiness):
            return candidate
    return IndexReadiness(
        repository=repository,
        retriever=retriever.name,
        status=IndexStatus.LOADING,
    )


def _install_page(app: FastAPI, static_dir: Path) -> None:
    index_path = static_dir / "index.html"
    assets_dir = static_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")
    favicon = static_dir / "favicon.svg"
    if favicon.is_file():

        @app.get("/favicon.svg", include_in_schema=False)
        def favicon_file() -> FileResponse:
            return FileResponse(favicon, media_type="image/svg+xml")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def page() -> Response:
        if index_path.is_file():
            return FileResponse(index_path, media_type="text/html; charset=utf-8")
        return HTMLResponse(
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            "<title>IssueSense</title></head><body><main><h1>IssueSense</h1>"
            "<p>The local API is running, but the page has not been built.</p>"
            "<pre>cd frontend\nnpm ci\nnpm run build</pre>"
            "</main></body></html>"
        )


__all__ = ["AppContext", "create_app"]
