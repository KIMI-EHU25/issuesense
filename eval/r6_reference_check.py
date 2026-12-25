"""Confirm moved R6 references with the import's GitHub token, resumably.

``outcome`` is either ``address`` (a definite GitHub address) or ``not_found``
(404/410).  A network error, 403, 429 or 5xx is not an answer: the tool saves
what it has, stops, and a later run continues with the unanswered addresses.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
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


class NotAnswered(Exception):
    """GitHub did not give a definite answer; try again in a later run."""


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
        if exc.code in (403, 429) or exc.code >= 500:
            raise NotAnswered(f"GitHub did not answer {old}: HTTP {exc.code}") from exc
        raise NotAnswered(f"GitHub returned HTTP {exc.code} for {old}") from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise NotAnswered(f"GitHub did not answer {old}: {type(exc).__name__}") from exc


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
            return 2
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
    raise SystemExit(main())
