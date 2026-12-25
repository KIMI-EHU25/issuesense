"""Confirm moved uv/ruff references with one read-only GitHub request each."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from r6_guard import FINAL_REPOSITORIES

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.evaluation.corpus import load_corpus
from issuesense.evaluation.history_policy import classify_unrecorded_change

RESULT_RE = re.compile(r"(?:api\.)?github\.com/(?:repos/)?([^/]+/[^/]+)/(?:issues|pull)/(\d+)")


def candidate_pairs(engine: Any, repositories: list[str]) -> list[tuple[str, str]]:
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


def _request(old: str) -> dict[str, object]:
    repo, number = old.split("#")
    url = f"https://api.github.com/repos/{repo}/issues/{number}"
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "IssueSense-R6-rehearsal-reference-check",
            "Accept": "application/vnd.github+json",
        },
    )
    error = ""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                final_url = response.geturl()
                status = int(response.status)
                matched = RESULT_RE.search(final_url)
                actual = f"{matched[1].lower()}#{matched[2]}" if matched else ""
                return {
                    "old": old,
                    "new": actual,
                    "status": status,
                    "requested_url": url,
                    "final_url": final_url,
                    "checked_at": datetime.now(UTC).isoformat(),
                }
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            error = str(exc)
            if attempt < 2:
                time.sleep((2, 5)[attempt])
    return {
        "old": old,
        "new": "",
        "status": None,
        "requested_url": url,
        "final_url": "",
        "checked_at": datetime.now(UTC).isoformat(),
        "error": error,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repositories", nargs="+", default=["astral-sh/uv", "astral-sh/ruff"])
    parser.add_argument(
        "--output", type=Path, default=Path("runs/r6-rehearsal/reference-confirmations.json")
    )
    args = parser.parse_args(argv)
    if set(args.repositories) & FINAL_REPOSITORIES:
        raise SystemExit("final repositories cannot be accessed for rehearsal")
    settings = load_settings()
    engine = make_engine(settings.evaluation_database_url)
    try:
        pairs = candidate_pairs(engine, args.repositories)
    finally:
        engine.dispose()
    for old, new in pairs:
        if any(old.startswith(slug + "#") for slug in FINAL_REPOSITORIES) or any(
            new.startswith(slug + "#") for slug in FINAL_REPOSITORIES
        ):
            raise SystemExit("a moved reference would touch a final repository")
    confirmations = [_request(old) for old, _candidate in pairs]
    payload = {
        "schema": "issuesense-r6-reference-confirmations-v1",
        "checked_at": datetime.now(UTC).isoformat(),
        "confirmations": confirmations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    confirmed = sum(
        1 for item, (old, new) in zip(confirmations, pairs, strict=True) if item["new"] == new
    )
    print(f"moved addresses {len(pairs)}, confirmed {confirmed}, output {args.output}")
    return 0 if confirmed == len(pairs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
