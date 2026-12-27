"""A small synchronous GitHub GraphQL client with bounded retries."""

from __future__ import annotations

import http.client
import json
import logging
import random
import re
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol

from issuesense.errors import (
    AuthenticationError,
    GitHubFatalError,
    GitHubRequestError,
    GraphQLResponseError,
    InvalidCursorError,
    PermissionDeniedError,
    RepositoryNotFoundError,
    RetryLimitError,
    TransportError,
)

logger = logging.getLogger(__name__)

GITHUB_GRAPHQL_URL = "https://api.github.com/graphql"
MAX_ATTEMPTS = 6
MAX_BACKOFF_SECONDS = 60.0
# The connection ended before GitHub had answered: 408 is a request timeout, and
# proxies in front of a server report a closed connection as 499.
INTERRUPTED_STATUS = frozenset({408, 499})


@dataclass(frozen=True)
class HTTPResponse:
    status_code: int
    headers: Mapping[str, str]
    body: bytes


class Transport(Protocol):
    def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        body: bytes,
        timeout: float,
    ) -> HTTPResponse: ...


class UrllibTransport:
    """HTTPS transport using only the Python standard library."""

    def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        body: bytes,
        timeout: float,
    ) -> HTTPResponse:
        request = urllib.request.Request(
            url,
            data=body,
            headers=dict(headers),
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return HTTPResponse(
                    status_code=response.status,
                    headers=dict(response.headers.items()),
                    body=response.read(),
                )
        except urllib.error.HTTPError as exc:
            try:
                response_body = exc.read()
            finally:
                exc.close()
            return HTTPResponse(
                status_code=exc.code,
                headers=dict(exc.headers.items()) if exc.headers else {},
                body=response_body,
            )
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            http.client.HTTPException,
        ) as exc:
            raise TransportError("GitHub network request failed") from exc


def resolve_github_token(
    environ: Mapping[str, str] | None = None,
    *,
    command_runner: Callable[[list[str]], str] | None = None,
) -> str:
    """Read a token from the environment or an already-authenticated gh CLI.

    The token is returned in memory only and is never logged.
    """

    values = environ if environ is not None else __import__("os").environ
    token = values.get("GITHUB_TOKEN", "").strip()
    if token:
        return token

    if command_runner is None:
        command_runner = _run_gh_auth_token
    try:
        token = command_runner(["gh", "auth", "token"]).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise AuthenticationError(
            "GitHub authentication is unavailable; set GITHUB_TOKEN or run gh auth login"
        ) from exc
    if not token:
        raise AuthenticationError(
            "GitHub authentication is unavailable; set GITHUB_TOKEN or run gh auth login"
        )
    return token


def _run_gh_auth_token(command: list[str]) -> str:
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if completed.returncode != 0:
        raise subprocess.SubprocessError("gh auth token failed")
    return completed.stdout


class GraphQLClient:
    """Execute GitHub GraphQL queries with bounded retries.

    A connection failure, timeout, 5xx response, or rate limit is retried up to
    six attempts.  GraphQL errors are also retried by default because callers
    may need to shrink a page after the retries are exhausted.
    """

    def __init__(
        self,
        token: str,
        *,
        endpoint: str = GITHUB_GRAPHQL_URL,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        random_source: random.Random | None = None,
        timeout: float = 30.0,
        max_attempts: int = MAX_ATTEMPTS,
        base_delay: float = 1.0,
    ) -> None:
        if max_attempts < 1 or max_attempts > MAX_ATTEMPTS:
            raise ValueError("max_attempts must be between 1 and 6")
        self._token = token
        self._endpoint = endpoint
        self._transport = transport or UrllibTransport()
        self._sleep = sleep
        self._clock = clock
        self._random = random_source or random.Random()
        self._timeout = timeout
        self._max_attempts = max_attempts
        self._base_delay = base_delay
        self.api_points_used = 0
        self.retry_count = 0

    def execute(
        self,
        query: str,
        variables: Mapping[str, object] | None = None,
    ) -> dict[str, Any]:
        payload = json.dumps(
            {"query": query, "variables": dict(variables or {})},
            separators=(",", ":"),
        ).encode("utf-8")

        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._transport.post(
                    self._endpoint,
                    headers=self._headers(),
                    body=payload,
                    timeout=self._timeout,
                )
            except TransportError:
                self._retry_or_raise(
                    attempt,
                    RetryLimitError("GitHub request failed after network retries"),
                    reason="network",
                )
                continue

            headers = {key.lower(): value for key, value in response.headers.items()}
            envelope = _decode_envelope(response.body)

            if response.status_code == 401:
                raise AuthenticationError("GitHub authentication failed")
            if response.status_code == 403:
                if _is_rate_limit_response(headers, envelope):
                    self._wait_for_rate_limit(attempt, headers, envelope)
                    continue
                raise PermissionDeniedError("GitHub denied permission for this request")
            if response.status_code == 429:
                self._wait_for_rate_limit(attempt, headers, envelope)
                continue
            if response.status_code == 404:
                raise GitHubRequestError("GitHub returned HTTP 404")
            if 500 <= response.status_code < 600 or response.status_code in INTERRUPTED_STATUS:
                self._retry_or_raise(
                    attempt,
                    RetryLimitError("GitHub request failed after server retries"),
                    reason="server",
                )
                continue
            if response.status_code != 200:
                raise GitHubRequestError(f"GitHub returned HTTP {response.status_code}")
            if envelope is None:
                self._retry_or_raise(
                    attempt,
                    GitHubRequestError("GitHub returned a non-JSON response"),
                    reason="response",
                )
                continue

            data = envelope.get("data")
            if not isinstance(data, dict):
                data = {}
            self._record_rate_limit(data, headers)
            errors = envelope.get("errors")
            if errors is not None and not isinstance(errors, list):
                errors = [errors]

            if errors:
                self._handle_graphql_errors(
                    errors,
                    data=data,
                    headers=headers,
                    envelope=envelope,
                    attempt=attempt,
                )
                continue
            if "data" not in envelope:
                self._retry_or_raise(
                    attempt,
                    GitHubRequestError("GitHub response omitted data"),
                    reason="response",
                )
                continue
            return data

        raise RetryLimitError("GitHub request failed after six attempts")

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"bearer {self._token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "local-issue-search/0.1",
        }

    def _record_rate_limit(self, data: dict[str, Any], headers: Mapping[str, str]) -> None:
        rate = data.get("rateLimit")
        if isinstance(rate, dict):
            cost = rate.get("cost")
            if isinstance(cost, int) and cost >= 0:
                self.api_points_used += cost

    def _handle_graphql_errors(
        self,
        errors: list[object],
        *,
        data: dict[str, Any],
        headers: Mapping[str, str],
        envelope: dict[str, Any],
        attempt: int,
    ) -> None:
        error_dicts = [error for error in errors if isinstance(error, dict)]
        error_types = tuple(_error_type(error) for error in error_dicts)
        issue_number = _issue_number_from_errors(data, error_dicts)

        if _has_invalid_cursor(error_dicts):
            raise InvalidCursorError("GitHub rejected the pagination cursor")
        if _is_rate_limit_response(headers, envelope) or any(
            item == "RATE_LIMITED" for item in error_types
        ):
            self._wait_for_rate_limit(attempt, headers, envelope)
            return
        if _has_fatal_graphql_error(error_dicts):
            raise GitHubFatalError("GitHub rejected the request as unauthorized or unavailable")
        if any(
            _error_type(error) == "NOT_FOUND" and _is_root_repository_error(error)
            for error in error_dicts
        ):
            raise RepositoryNotFoundError("The configured GitHub repository was not found")

        self._retry_or_raise(
            attempt,
            GraphQLResponseError(error_types, issue_number=issue_number),
            reason="graphql",
        )

    def _wait_for_rate_limit(
        self,
        attempt: int,
        headers: Mapping[str, str],
        envelope: dict[str, Any] | None,
    ) -> None:
        if attempt >= self._max_attempts:
            raise RetryLimitError("GitHub rate limit remained after six attempts")
        delay = _rate_limit_delay(headers, envelope, self._clock())
        if delay is None:
            delay = self._backoff_delay(attempt)
        self.retry_count += 1
        logger.warning("Waiting for GitHub rate-limit reset before retry %d/6", attempt + 1)
        self._sleep(delay)

    def _retry_or_raise(
        self,
        attempt: int,
        terminal_error: Exception,
        *,
        reason: str,
    ) -> None:
        if attempt >= self._max_attempts:
            raise terminal_error
        self.retry_count += 1
        delay = self._backoff_delay(attempt)
        logger.warning(
            "Retrying GitHub request (%d/6, %s)",
            attempt + 1,
            reason,
        )
        self._sleep(delay)

    def _backoff_delay(self, attempt: int) -> float:
        ceiling = min(MAX_BACKOFF_SECONDS, self._base_delay * (2 ** (attempt - 1)))
        return self._random.uniform(0.0, ceiling)


# PostgreSQL text cannot hold U+0000, and half a surrogate pair is no valid
# UTF-8. Both occur in issues that quote binary output.
_NOT_STORABLE = re.compile("[\x00\ud800-\udfff]")


def _storable(value: Any) -> Any:
    """Replace each character that no database can store by U+FFFD, in all texts."""

    if isinstance(value, str):
        return _NOT_STORABLE.sub("\ufffd", value)
    if isinstance(value, list):
        return [_storable(item) for item in value]
    if isinstance(value, dict):
        return {key: _storable(item) for key, item in value.items()}
    return value


def _decode_envelope(body: bytes) -> dict[str, Any] | None:
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return _storable(parsed) if isinstance(parsed, dict) else None


def _error_type(error: dict[str, object]) -> str:
    value = error.get("type")
    return value.upper() if isinstance(value, str) and value else "GRAPHQL_ERROR"


def _error_path(error: dict[str, object]) -> list[object]:
    value = error.get("path")
    return value if isinstance(value, list) else []


def _has_invalid_cursor(errors: Sequence[dict[str, object]]) -> bool:
    for error in errors:
        message = error.get("message")
        if isinstance(message, str) and "cursor" in message.lower():
            return True
    return any(_error_type(error).startswith("INVALID_CURSOR") for error in errors)


def _has_fatal_graphql_error(errors: Sequence[dict[str, object]]) -> bool:
    return any(
        _error_type(error) in {"UNAUTHORIZED", "BAD_CREDENTIALS", "INSUFFICIENT_SCOPES"}
        for error in errors
    )


def _is_root_repository_error(error: dict[str, object]) -> bool:
    path = _error_path(error)
    return path == ["repository"]


def _issue_number_from_errors(
    data: dict[str, Any],
    errors: Sequence[dict[str, object]],
) -> int | None:
    for error in errors:
        current: object = data
        for segment in _error_path(error):
            if isinstance(segment, str) and isinstance(current, dict):
                current = current.get(segment)
            elif isinstance(segment, int) and isinstance(current, list):
                if segment < 0 or segment >= len(current):
                    break
                current = current[segment]
            else:
                break
            if isinstance(current, dict):
                number = current.get("number")
                node_id = current.get("id")
                if isinstance(number, int) and isinstance(node_id, str):
                    return number
    return None


def _header(headers: Mapping[str, str], name: str) -> str | None:
    for key, value in headers.items():
        if key.lower() == name:
            return value
    return None


def _is_rate_limit_response(
    headers: Mapping[str, str],
    envelope: dict[str, Any] | None,
) -> bool:
    if _header(headers, "retry-after") is not None:
        return True
    remaining = _header(headers, "x-ratelimit-remaining")
    if remaining is not None:
        try:
            if int(remaining) <= 0:
                return True
        except ValueError:
            pass
    if envelope is not None:
        errors = envelope.get("errors")
        if isinstance(errors, list):
            for error in errors:
                if isinstance(error, dict) and _error_type(error) == "RATE_LIMITED":
                    return True
        data = envelope.get("data")
        if isinstance(data, dict):
            rate = data.get("rateLimit")
            if isinstance(rate, dict) and rate.get("remaining") == 0:
                return True
        if _mentions_secondary_rate_limit(envelope):
            return True
    return False


def _message_strings(envelope: dict[str, Any] | None) -> list[str]:
    if envelope is None:
        return []
    messages: list[str] = []
    message = envelope.get("message")
    if isinstance(message, str):
        messages.append(message)
    errors = envelope.get("errors")
    if isinstance(errors, list):
        messages.extend(
            error["message"]
            for error in errors
            if isinstance(error, dict) and isinstance(error.get("message"), str)
        )
    return messages


def _mentions_secondary_rate_limit(envelope: dict[str, Any] | None) -> bool:
    return any("secondary rate limit" in message.lower() for message in _message_strings(envelope))


def _rate_limit_remaining(
    headers: Mapping[str, str],
    envelope: dict[str, Any] | None,
) -> int | None:
    remaining = _header(headers, "x-ratelimit-remaining")
    if remaining is not None:
        with suppress(ValueError):
            return int(remaining)
    if envelope is not None:
        data = envelope.get("data")
        if isinstance(data, dict):
            rate = data.get("rateLimit")
            if isinstance(rate, dict):
                value = rate.get("remaining")
                if isinstance(value, int) and not isinstance(value, bool):
                    return value
    return None


def _parse_retry_after(value: str, now: float) -> float | None:
    with suppress(ValueError):
        return max(0.0, float(value))
    with suppress(TypeError, ValueError, OverflowError):
        return max(0.0, parsedate_to_datetime(value).timestamp() - now)
    return None


def _reset_delay(
    headers: Mapping[str, str],
    envelope: dict[str, Any] | None,
    now: float,
) -> float | None:
    candidates: list[float] = []
    reset = _header(headers, "x-ratelimit-reset")
    if reset is not None:
        with suppress(ValueError):
            candidates.append(max(0.0, float(reset) - now + 1.0))
    if envelope is not None:
        data = envelope.get("data")
        if isinstance(data, dict):
            rate = data.get("rateLimit")
            if isinstance(rate, dict):
                reset_at = rate.get("resetAt")
                if isinstance(reset_at, str):
                    with suppress(ValueError):
                        parsed = datetime.fromisoformat(reset_at.replace("Z", "+00:00"))
                        if parsed.tzinfo is None:
                            parsed = parsed.replace(tzinfo=UTC)
                        candidates.append(max(0.0, parsed.timestamp() - now + 1.0))
    return max(candidates) if candidates else None


def _rate_limit_delay(
    headers: Mapping[str, str],
    envelope: dict[str, Any] | None,
    now: float,
) -> float | None:
    retry_after = _header(headers, "retry-after")
    if retry_after is not None:
        parsed_retry_after = _parse_retry_after(retry_after, now)
        if parsed_retry_after is not None:
            return parsed_retry_after

    remaining = _rate_limit_remaining(headers, envelope)
    reset_delay = _reset_delay(headers, envelope, now) if remaining == 0 else None
    if _mentions_secondary_rate_limit(envelope):
        return max(60.0, reset_delay or 0.0)
    if remaining == 0:
        return reset_delay
    return None
