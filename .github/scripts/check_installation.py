"""Check a running IssueSense server the way a user would use it.

Usage: python .github/scripts/check_installation.py astral-sh/uv [--rounds 5]

Uses only the standard library and talks only to 127.0.0.1:8010. The output has
numbers, methods and times, never text of an issue.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from typing import Any

BASE = "http://127.0.0.1:8010"
QUERIES = (
    "the command stops because permission to the cache folder is denied",
    "wrong python version is selected inside a virtual environment",
    "certificate verify failed behind a company proxy",
    "lock file changes on every run although nothing was edited",
    "error: failed to download metadata, connection reset by peer",
)


def call(path: str, payload: dict[str, object] | None = None) -> tuple[int, bytes]:
    data = None if payload is None else json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"} if data else {}
    request = urllib.request.Request(BASE + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAILED: {message}")


def wait_until_ready(repository: str, seconds: float) -> float:
    """Wait until both methods of the repository are ready."""

    started = time.monotonic()
    states: dict[str, str] = {}
    while time.monotonic() - started < seconds:
        try:
            _, body = call("/health/ready")
            states = {
                item["retriever"]: item["status"]
                for item in json.loads(body)["indexes"]
                if item["repository"] == repository
            }
        except (urllib.error.URLError, ConnectionError):
            states = {}
        if states.get("bm25") == "ready" and states.get("dense") == "ready":
            return time.monotonic() - started
        time.sleep(0.5)
    raise SystemExit(f"FAILED: not ready after {seconds:.0f} s: {states}")


def search(repository: str, query: str, method: str | None) -> tuple[dict[str, Any], float]:
    payload: dict[str, object] = {"repository": repository, "query": query, "limit": 10}
    if method:
        payload["retriever"] = method
    started = time.perf_counter()
    status, body = call("/api/v1/search", payload)
    elapsed = (time.perf_counter() - started) * 1000
    require(status == 200, f"search answered {status}")
    answer: dict[str, Any] = json.loads(body)
    use = answer["retriever"]
    require(use["used"] == (method or "dense"), f"{method} was answered by {use['used']}")
    require(use["fallback_reason"] is None, "a replacement method was used")
    require(not answer["is_fixture"], "the answer is test data")
    require([r["rank"] for r in answer["results"]] == list(range(1, 11)), "not ten ranked results")
    return answer, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--wait", type=float, default=300)
    args = parser.parse_args()
    repository: str = args.repository

    ready = wait_until_ready(repository, args.wait)
    status, page = call("/")
    require(status == 200 and b"/assets/" in page, "the page is not served")

    ranks: dict[str, list[list[int]]] = {}
    times: dict[str, list[float]] = {}
    evidence = 0
    for method in ("dense", "bm25", None):
        name = method or "default"
        for query in QUERIES:
            for _ in range(args.rounds):
                answer, elapsed = search(repository, query, method)
                times.setdefault(name, []).append(elapsed)
            ranks.setdefault(name, []).append(
                [r["issue"]["ref"]["number"] for r in answer["results"]]
            )
            evidence += answer["evidence_available"]
    require(ranks["default"] == ranks["dense"], "the default differs from Semantic Search")
    require(ranks["dense"] != ranks["bm25"], "both methods give the same lists")

    number = ranks["dense"][0][0]
    status, body = call(f"/api/v1/issues/{repository}/{number}")
    require(status == 200, f"issue view answered {status}")
    require(json.loads(body)["summary"]["ref"]["number"] == number, "wrong issue")
    status, body = call(f"/api/v1/issues/{repository}/{number}/evidence")
    require(status == 200, f"evidence answered {status}")
    availability = json.loads(body)["availability"]

    report = {
        "repository": repository,
        "seconds_until_ready": round(ready, 1),
        "median_ms": {name: round(statistics.median(v), 1) for name, v in times.items()},
        "slowest_ms": {name: round(max(v), 1) for name, v in times.items()},
        "answers_with_evidence": f"{evidence} of {3 * len(QUERIES)}",
        "evidence_of_first_result": availability,
        "first_results": {name: [r[0] for r in v] for name, v in ranks.items()},
    }
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
