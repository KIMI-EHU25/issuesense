from __future__ import annotations

import json
import logging
import random
from collections.abc import Mapping, Sequence

import pytest

from issuesense.errors import (
    AuthenticationError,
    GitHubRequestError,
    GraphQLResponseError,
    InvalidCursorError,
    PermissionDeniedError,
    RepositoryNotFoundError,
    RetryLimitError,
    TransportError,
)
from issuesense.github.client import GraphQLClient, HTTPResponse, resolve_github_token


class QueueTransport:
    def __init__(self, items: Sequence[HTTPResponse | Exception]) -> None:
        self.items = list(items)
        self.calls = 0

    def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        body: bytes,
        timeout: float,
    ) -> HTTPResponse:
        self.calls += 1
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class MaxJitter(random.Random):
    def uniform(self, a: float, b: float) -> float:
        return b


def _response(
    payload: object,
    *,
    status: int = 200,
    headers: dict[str, str] | None = None,
) -> HTTPResponse:
    return HTTPResponse(
        status_code=status,
        headers=headers or {},
        body=json.dumps(payload).encode("utf-8"),
    )


def _success(*, cost: int = 1, extra: dict[str, object] | None = None) -> HTTPResponse:
    data: dict[str, object] = {
        "rateLimit": {
            "cost": cost,
            "remaining": 4999,
            "resetAt": "2025-01-01T00:00:00Z",
        }
    }
    if extra:
        data.update(extra)
    return _response({"data": data})


def _graphql_error(
    error_type: str,
    *,
    path: list[object] | None = None,
    message: str = "example error category",
    data: dict[str, object] | None = None,
) -> HTTPResponse:
    error: dict[str, object] = {"type": error_type, "message": message}
    if path is not None:
        error["path"] = path
    payload: dict[str, object] = {"errors": [error]}
    if data is not None:
        payload["data"] = data
    return _response(payload)


def _client(
    transport: QueueTransport,
    sleeps: list[float],
    *,
    clock: float = 1_000.0,
) -> GraphQLClient:
    return GraphQLClient(
        "test-token-value",
        transport=transport,
        sleep=sleeps.append,
        clock=lambda: clock,
        random_source=MaxJitter(1),
        max_attempts=6,
    )


def test_successful_request_records_api_points() -> None:
    transport = QueueTransport([_success(cost=2, extra={"viewer": {"login": "x"}})])
    sleeps: list[float] = []
    data = _client(transport, sleeps).execute("query Example { viewer { login } }")
    assert data["viewer"] == {"login": "x"}
    assert transport.calls == 1
    assert sleeps == []


def test_connection_reset_is_retried_then_succeeds() -> None:
    transport = QueueTransport([TransportError("reset"), _success()])
    sleeps: list[float] = []
    client = _client(transport, sleeps)
    client.execute("query Example { viewer { login } }")
    assert transport.calls == 2
    assert client.retry_count == 1
    assert len(sleeps) == 1
    assert 0.0 <= sleeps[0] <= 1.0


def test_502_is_retried_then_succeeds() -> None:
    transport = QueueTransport([_response("bad gateway", status=502), _success()])
    sleeps: list[float] = []
    client = _client(transport, sleeps)
    client.execute("query Example { viewer { login } }")
    assert transport.calls == 2
    assert client.retry_count == 1


@pytest.mark.parametrize("status", [408, 499])
def test_a_request_that_ended_before_the_answer_is_retried(status: int) -> None:
    transport = QueueTransport([_response("closed", status=status), _success()])
    client = _client(transport, [])
    client.execute("query Example { viewer { login } }")
    assert (transport.calls, client.retry_count) == (2, 1)
    exhausted = _client(QueueTransport([_response("closed", status=status)] * 6), [])
    with pytest.raises(RetryLimitError):
        exhausted.execute("query Example { viewer { login } }")


@pytest.mark.parametrize("status", [400, 418, 422])
def test_another_client_error_is_no_network_interruption(status: int) -> None:
    transport = QueueTransport([_response("refused", status=status)])
    with pytest.raises(GitHubRequestError):
        _client(transport, []).execute("query Example { viewer { login } }")
    assert transport.calls == 1


def test_rate_limit_reset_is_obeyed() -> None:
    limited = _response(
        {"message": "rate limited"},
        status=403,
        headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1120"},
    )
    transport = QueueTransport([limited, _success()])
    sleeps: list[float] = []
    client = _client(transport, sleeps, clock=1_000.0)
    client.execute("query Example { viewer { login } }")
    assert sleeps == [121.0]
    assert client.retry_count == 1


def test_retry_after_is_obeyed() -> None:
    limited = _response(
        {"message": "slow down"},
        status=429,
        headers={"Retry-After": "7"},
    )
    transport = QueueTransport([limited, _success()])
    sleeps: list[float] = []
    client = _client(transport, sleeps, clock=1_000.0)
    client.execute("query Example { viewer { login } }")
    assert sleeps == [7.0]


def test_retry_after_wins_over_hourly_rate_limit_reset() -> None:
    limited = _response(
        {"message": "secondary limit"},
        status=403,
        headers={
            "Retry-After": "60",
            "X-RateLimit-Remaining": "0",
            "X-RateLimit-Reset": "4001",
        },
    )
    transport = QueueTransport([limited, _success()])
    sleeps: list[float] = []
    _client(transport, sleeps, clock=1_000.0).execute("query Example { viewer { login } }")
    assert sleeps == [60.0]


def test_secondary_rate_limit_without_retry_after_waits_at_least_sixty_seconds() -> None:
    limited = _response(
        {"message": "You have exceeded a secondary rate limit. Please wait."},
        status=403,
    )
    transport = QueueTransport([limited, _success()])
    sleeps: list[float] = []
    _client(transport, sleeps, clock=1_000.0).execute("query Example { viewer { login } }")
    assert sleeps == [60.0]


def test_attempts_exhausted_stops_at_six_and_uses_bounded_backoff() -> None:
    transport = QueueTransport([_response("bad gateway", status=502) for _ in range(6)])
    sleeps: list[float] = []
    client = _client(transport, sleeps)
    with pytest.raises(RetryLimitError):
        client.execute("query Example { viewer { login } }")
    assert transport.calls == 6
    assert client.retry_count == 5
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 16.0]


def test_bad_credentials_stop_at_once() -> None:
    transport = QueueTransport([_response({"message": "Bad credentials"}, status=401)])
    sleeps: list[float] = []
    client = _client(transport, sleeps)
    with pytest.raises(AuthenticationError):
        client.execute("query Example { viewer { login } }")
    assert transport.calls == 1
    assert sleeps == []
    assert client.retry_count == 0


def test_missing_permission_stops_at_once() -> None:
    transport = QueueTransport([_response({"message": "Forbidden"}, status=403)])
    with pytest.raises(PermissionDeniedError):
        _client(transport, []).execute("query Example { viewer { login } }")
    assert transport.calls == 1


def test_unknown_repository_graphql_error_stops_at_once() -> None:
    transport = QueueTransport(
        [_graphql_error("NOT_FOUND", path=["repository"], message="Could not resolve")]
    )
    with pytest.raises(RepositoryNotFoundError):
        _client(transport, []).execute("query Example { repository { id } }")
    assert transport.calls == 1


def test_graphql_errors_are_retried_then_succeed() -> None:
    failed = _graphql_error("INTERNAL", path=["repository", "issues", "nodes", 0])
    transport = QueueTransport([failed, _success()])
    sleeps: list[float] = []
    client = _client(transport, sleeps)
    client.execute("query Example { viewer { login } }")
    assert transport.calls == 2
    assert client.retry_count == 1


def test_persistent_graphql_error_identifies_issue_and_stops_after_six() -> None:
    data = {
        "rateLimit": {"cost": 1, "remaining": 4_000, "resetAt": "2025-01-01T00:00:00Z"},
        "repository": {
            "issues": {
                "edges": [
                    {
                        "node": {
                            "id": "I_issue42",
                            "number": 42,
                            "title": "SENSITIVE_ISSUE_TEXT",
                        }
                    }
                ]
            }
        },
    }
    error = _graphql_error(
        "GRAPHQL_ERROR",
        path=["repository", "issues", "edges", 0, "node", "userContentEdits"],
        message="SENSITIVE_ISSUE_TEXT",
        data=data,
    )
    transport = QueueTransport([error for _ in range(6)])
    sleeps: list[float] = []
    client = _client(transport, sleeps)
    with pytest.raises(GraphQLResponseError) as caught:
        client.execute("query Example { viewer { login } }")
    assert caught.value.issue_number == 42
    assert caught.value.error_types == ("GRAPHQL_ERROR",)
    assert transport.calls == 6
    assert len(sleeps) == 5


def test_invalid_cursor_stops_immediately() -> None:
    response = _graphql_error(
        "GRAPHQL_ERROR",
        path=["repository", "issues"],
        message="Invalid cursor supplied",
    )
    transport = QueueTransport([response])
    with pytest.raises(InvalidCursorError):
        _client(transport, []).execute("query Example { viewer { login } }")
    assert transport.calls == 1


def test_token_resolution_prefers_environment_and_falls_back_to_gh() -> None:
    calls: list[list[str]] = []

    def runner(command: list[str]) -> str:
        calls.append(command)
        return "from-gh\n"

    assert resolve_github_token({"GITHUB_TOKEN": " from-env "}, command_runner=runner) == (
        "from-env"
    )
    assert calls == []
    assert resolve_github_token({}, command_runner=runner) == "from-gh"
    assert calls == [["gh", "auth", "token"]]
    with pytest.raises(AuthenticationError):
        resolve_github_token({}, command_runner=lambda command: "")


def test_logs_never_include_token_headers_or_issue_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    token = "SECRET_TOKEN_VALUE"
    issue_text = "SENSITIVE_ISSUE_TEXT"
    data = {
        "rateLimit": {"cost": 1, "remaining": 4_000, "resetAt": "2025-01-01T00:00:00Z"},
        "repository": {
            "issues": {
                "edges": [
                    {
                        "node": {
                            "id": "I_issue42",
                            "number": 42,
                            "title": issue_text,
                        }
                    }
                ]
            }
        },
    }
    errors = [
        _graphql_error(
            "GRAPHQL_ERROR",
            path=["repository", "issues", "edges", 0, "node", "userContentEdits"],
            message=issue_text,
            data=data,
        )
        for _ in range(6)
    ]
    client = GraphQLClient(
        token,
        transport=QueueTransport(errors),
        sleep=lambda seconds: None,
        random_source=MaxJitter(1),
    )
    with caplog.at_level(logging.DEBUG), pytest.raises(GraphQLResponseError):
        client.execute("query Example { viewer { login } }")
    captured = "\n".join(record.getMessage() for record in caplog.records)
    assert token not in captured
    assert "Authorization" not in captured
    assert "bearer" not in captured.lower()
    assert issue_text not in captured


def test_characters_that_no_database_stores_are_replaced_in_every_text() -> None:
    body = (
        rb'{"data": {"rateLimit": {"cost": 1, "remaining": 4999,'
        rb' "resetAt": "2025-01-01T00:00:00Z"},'
        rb' "node": {"title": "a\u0000b", "labels": ["x\ud800y", "plain"],'
        rb' "edits": [{"diff": "\udc00 \ud83d\ude00 \u0001\t\n"}], "number": 7, "closed": null}}}'
    )
    transport = QueueTransport([HTTPResponse(status_code=200, headers={}, body=body)])
    data = GraphQLClient("token", transport=transport).execute("query { x }", {})
    assert data["node"] == {
        "title": "a\ufffdb",
        "labels": ["x\ufffdy", "plain"],
        "edits": [{"diff": "\ufffd \U0001f600 \u0001\t\n"}],
        "number": 7,
        "closed": None,
    }
    json.dumps(data, ensure_ascii=False).encode("utf-8")
