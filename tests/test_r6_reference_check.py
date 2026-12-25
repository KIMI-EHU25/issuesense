from __future__ import annotations

import json
import sys
from collections.abc import Sequence
import urllib.error
from dataclasses import dataclass
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import r6_reference_check  # type: ignore[import-not-found]  # noqa: E402
from r6_guard import R6FreezeError  # type: ignore[import-not-found]  # noqa: E402


@dataclass
class _Response:
    url: str
    status: int = 200
    html_url: str = ""

    def read(self) -> bytes:
        return json.dumps({"html_url": self.html_url}).encode()

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def geturl(self) -> str:
        return self.url


def test_answer_sends_neutral_user_agent() -> None:
    seen: dict[str, str] = {}

    def opener(request: object, **kwargs: object) -> _Response:
        assert hasattr(request, "get_header")
        seen["ua"] = str(request.get_header("User-agent"))
        return _Response(
            "https://api.github.com/repos/new/repo/issues/9",
            html_url="https://github.com/new/repo/issues/9",
        )

    r6_reference_check._answer("old/repo#7", token="t", opener=opener)
    assert seen["ua"] == "local-issue-search/0.1"


def test_answer_classifies_definite_response() -> None:
    record = r6_reference_check._answer(
        "old/repo#7",
        token="t",
        opener=lambda *a, **k: _Response(
            "https://api.github.com/repos/new/repo/issues/9",
            html_url="https://github.com/new/repo/issues/9",
        ),
    )
    assert record["outcome"] == "address"
    assert record["new"] == "new/repo#9"


@pytest.mark.parametrize("status", [403, 429, 500, 502])
def test_answer_treats_forbidden_rate_or_server_as_not_answered(status: int) -> None:
    def opener(*args: object, **kwargs: object) -> object:
        raise urllib.error.HTTPError("https://api.github.com/x", status, "no", Message(), None)

    with pytest.raises(r6_reference_check.NotAnswered):
        r6_reference_check._answer("old/repo#7", token="t", opener=opener)


@pytest.mark.parametrize("status", [404, 410])
def test_answer_treats_not_found_as_an_answer(status: int) -> None:
    def opener(*args: object, **kwargs: object) -> object:
        raise urllib.error.HTTPError("https://api.github.com/x", status, "no", Message(), None)

    record = r6_reference_check._answer("old/repo#7", token="t", opener=opener)
    assert record["outcome"] == "not_found"
    assert record["new"] is None


def test_answer_treats_network_error_as_not_answered() -> None:
    def opener(*args: object, **kwargs: object) -> object:
        raise urllib.error.URLError("reset")

    with pytest.raises(r6_reference_check.NotAnswered):
        r6_reference_check._answer("old/repo#7", token="t", opener=opener)


def test_reference_run_stops_and_continues_where_it_was(tmp_path: Path) -> None:
    candidates = [("a/r#1", "b/r#1"), ("a/r#2", "b/r#2"), ("a/r#3", "b/r#3")]
    state = tmp_path / "refs.json"
    seen: list[str] = []

    def first(old: str, **kwargs: object) -> dict[str, object]:
        seen.append(old)
        if old == "a/r#2":
            raise r6_reference_check.NotAnswered("network reset")
        return {"old": old, "new": "b/r#" + old.rsplit("#", 1)[1], "outcome": "address"}

    assert r6_reference_check.run(candidates, state, token="t", answer=first) == 2
    payload = json.loads(state.read_text())
    assert [x["old"] for x in payload["confirmations"]] == ["a/r#1"]
    assert payload["last_unanswered"]["old"] == "a/r#2"

    def second(old: str, **kwargs: object) -> dict[str, object]:
        seen.append(old)
        return {"old": old, "new": "b/r#" + old.rsplit("#", 1)[1], "outcome": "address"}

    assert r6_reference_check.run(candidates, state, token="t", answer=second) == 0
    assert seen == ["a/r#1", "a/r#2", "a/r#2", "a/r#3"]
    payload = json.loads(state.read_text())
    assert {x["old"] for x in payload["confirmations"]} == {"a/r#1", "a/r#2", "a/r#3"}


def test_dataset_confirmations_refuse_open_addresses() -> None:
    payload: dict[str, Any] = {"candidates": [{"old": "a/r#1"}], "confirmations": []}
    with pytest.raises(ValueError, match="open reference address"):
        r6_reference_check.validate_confirmations(payload)
    payload["confirmations"] = [{"old": "a/r#1", "new": None, "outcome": "not_found"}]
    assert r6_reference_check.validate_confirmations(payload)


def test_final_reference_access_requires_and_accepts_valid_protocol_freeze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "refs.json"
    with pytest.raises(R6FreezeError):
        r6_reference_check.main(["--repositories", "microsoft/playwright", "--output", str(output)])

    called: list[object] = []
    seen: list[list[tuple[str, str]]] = []
    monkeypatch.setattr(r6_reference_check, "require_r6_database", lambda *a, **k: "issuesense_r6")

    def record_run(candidates: Sequence[tuple[str, str]], output: object, **kwargs: object) -> int:
        seen.append(list(candidates))
        return 0

    monkeypatch.setattr(r6_reference_check, "run", record_run)

    def record_valid(path: object) -> dict[str, object]:
        called.append(path)
        return {}

    monkeypatch.setattr(r6_reference_check, "validate_protocol_freeze", record_valid)
    monkeypatch.setattr(
        r6_reference_check,
        "candidate_pairs",
        lambda engine, repositories: [("microsoft/playwright#1", "microsoft/playwright#2")],
    )
    monkeypatch.setattr(r6_reference_check, "resolve_github_token", lambda: "test-token")
    monkeypatch.setattr(
        r6_reference_check,
        "load_settings",
        lambda: type("S", (), {"evaluation_database_url": "sqlite://"})(),
    )
    monkeypatch.setattr(r6_reference_check, "make_engine", lambda url: _Engine())
    assert (
        r6_reference_check.main(["--repositories", "microsoft/playwright", "--output", str(output)])
        == 0
    )
    assert len(called) == 1
    assert seen == [[("microsoft/playwright#1", "microsoft/playwright#2")]]


class _Engine:
    def dispose(self) -> None:
        return None
