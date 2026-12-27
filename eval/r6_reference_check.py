"""Confirm moved R6 references with the import's GitHub token, resumably.

``outcome`` is either ``address`` (a definite GitHub address) or ``not_found``
(404/410).  Everything else is not an answer: the tool saves what it has and
stops.  Exit code 75 names an interruption by the network, a rate limit or a
server error; only then may a later run ask for the open addresses again.
"""

from __future__ import annotations

import argparse
import errno
import json
import re
import socket
import ssl
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from typing import Any

from r6_db import require_r6_database
from r6_freeze import validate_protocol_freeze
from r6_guard import FINAL_REPOSITORIES

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.evaluation.corpus import load_corpus
from issuesense.evaluation.history_policy import classify_unrecorded_change
from issuesense.github.client import resolve_github_token

RESULT_RE = re.compile(r"^https://github\.com/([^/]+/[^/]+)/(?:issues|pull)/(\d+)(?:#.*)?$")
SCHEMA = "issuesense-r6-reference-confirmations-v1"
ANSWERED = {"address", "not_found"}
NETWORK_PAUSE = 75
NETWORK_ERRNO = {errno.ENETDOWN, errno.ENETUNREACH, errno.EHOSTDOWN, errno.EHOSTUNREACH}


class NotAnswered(Exception):
    """GitHub did not give a definite answer. The run stops; a person looks."""


class NetworkInterrupted(NotAnswered):
    """The network, a rate limit or a server error: the next run may ask again."""


def _is_network_interruption(exc: BaseException) -> bool:
    cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(cause, ssl.SSLCertVerificationError):
        return False
    return isinstance(
        cause, (TimeoutError, ConnectionError, socket.gaierror, ssl.SSLError, HTTPException)
    ) or (isinstance(cause, OSError) and cause.errno in NETWORK_ERRNO)


def _may_ask_again(exc: urllib.error.HTTPError) -> bool:
    if exc.code == 403:  # a rate limit if GitHub says so, else a missing permission
        return bool(exc.headers) and (
            exc.headers.get("retry-after") is not None
            or exc.headers.get("x-ratelimit-remaining") == "0"
        )
    return exc.code in (408, 429, 499) or exc.code >= 500


def candidate_pairs(engine: Any, repositories: Sequence[str]) -> list[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for slug in repositories:
        corpus = load_corpus(engine, slug)
        for issue in corpus.issues:
            if not issue.body_versions:
                continue
            last = issue.body_versions[-1]
            if last.is_gap or (last.text or "") == (issue.current_body or ""):
                continue
            _category, moved = classify_unrecorded_change(
                last.text or "", issue.current_body or "", slug, {}
            )
            pairs.update(moved)
    return sorted(pairs)


def _answer(old: str, *, token: str, opener: Callable[..., Any]) -> dict[str, object]:
    repo, number = old.split("#")
    url = f"https://api.github.com/repos/{repo}/issues/{number}"
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "User-Agent": "local-issue-search/0.1",
            "Accept": "application/vnd.github+json",
        },
    )
    try:
        with opener(request, timeout=30) as response:
            final_url = str(response.geturl())
            status = int(response.status)
            try:
                answer = json.loads(response.read())
            except (ValueError, TypeError) as exc:
                raise NotAnswered(f"GitHub returned a non-JSON answer for {old}") from exc
            html_url = answer.get("html_url") if isinstance(answer, dict) else None
            matched = RESULT_RE.fullmatch(str(html_url or ""))
            if matched:
                return {
                    "old": old,
                    "new": f"{matched[1].lower()}#{matched[2]}",
                    "outcome": "address",
                    "status": status,
                    "requested_url": url,
                    "final_url": final_url,
                    "html_url": str(html_url),
                    "checked_at": datetime.now(UTC).isoformat(),
                }
            raise NotAnswered(f"GitHub returned a non-address answer for {old}")
    except urllib.error.HTTPError as exc:
        if exc.code in (404, 410):
            return {
                "old": old,
                "new": None,
                "outcome": "not_found",
                "status": exc.code,
                "requested_url": url,
                "final_url": "",
                "checked_at": datetime.now(UTC).isoformat(),
            }
        kind = NetworkInterrupted if _may_ask_again(exc) else NotAnswered
        raise kind(f"GitHub did not answer {old}: HTTP {exc.code}") from exc
    except (OSError, HTTPException) as exc:
        kind = NetworkInterrupted if _is_network_interruption(exc) else NotAnswered
        raise kind(f"GitHub did not answer {old}: {type(exc).__name__}") from exc


def _state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema": SCHEMA, "candidates": [], "confirmations": []}
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ValueError("unsupported reference confirmation schema")
    return payload


def run(
    candidates: Sequence[tuple[str, str]],
    output: Path,
    *,
    token: str,
    answer: Callable[..., dict[str, object]] = _answer,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> int:
    state = _state(output)
    old_candidates = [{"old": old, "candidate_new": new} for old, new in candidates]
    confirmations = list(state.get("confirmations", []))
    answered = {str(item.get("old")) for item in confirmations if item.get("outcome") in ANSWERED}
    state.update(
        schema=SCHEMA,
        candidates=old_candidates,
        confirmations=confirmations,
        checked_at=datetime.now(UTC).isoformat(),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    for old, _candidate in candidates:
        if old in answered:
            continue
        try:
            record = answer(old, token=token, opener=opener)
        except NotAnswered as exc:
            state["checked_at"] = datetime.now(UTC).isoformat()
            state["confirmations"] = confirmations
            state["last_unanswered"] = {"old": old, "reason": str(exc)}
            output.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
            print(f"not answered: {old}: {exc}")
            print(f"saved {len(confirmations)} answers to {output}; run again to continue")
            return NETWORK_PAUSE if isinstance(exc, NetworkInterrupted) else 2
        confirmations.append(record)
        answered.add(old)
        state["confirmations"] = confirmations
        state.pop("last_unanswered", None)
        state["checked_at"] = datetime.now(UTC).isoformat()
        output.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    print(f"answered {len(answered)} of {len(candidates)} moved addresses")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repositories", nargs="+", default=["astral-sh/uv", "astral-sh/ruff"])
    parser.add_argument("--output", type=Path, default=Path("runs/r6/reference-confirmations.json"))
    parser.add_argument("--protocol-freeze", type=Path)
    args = parser.parse_args(argv)
    if args.protocol_freeze is not None or set(args.repositories) & FINAL_REPOSITORIES:
        validate_protocol_freeze(args.protocol_freeze)
    require_r6_database(args.repositories)
    settings = load_settings()
    engine = make_engine(settings.evaluation_database_url)
    try:
        pairs = candidate_pairs(engine, args.repositories)
    finally:
        engine.dispose()
    return run(pairs, args.output, token=resolve_github_token())


def validate_confirmations(payload: Mapping[str, Any]) -> list[dict[str, object]]:
    """Refuse an open (unanswered) address list at the dataset builder boundary."""

    confirmations = payload.get("confirmations")
    if not isinstance(confirmations, list):
        raise ValueError("reference confirmations are missing")
    by_old = {str(item.get("old")): item for item in confirmations if isinstance(item, dict)}
    for old, item in by_old.items():
        if item.get("outcome") not in ANSWERED:
            raise ValueError(f"open reference address: {old}")
    candidates = payload.get("candidates", [])
    if isinstance(candidates, list):
        missing = [
            str(item.get("old"))
            for item in candidates
            if isinstance(item, dict) and str(item.get("old")) not in by_old
        ]
        if missing:
            raise ValueError("open reference address: " + ", ".join(missing[:3]))
    return [dict(item) for item in confirmations if isinstance(item, dict)]


if __name__ == "__main__":
    from issuesense.safe_output import run_safely

    raise SystemExit(run_safely(main))
