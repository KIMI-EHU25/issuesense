"""HTTP smoke check for the R2c Linux no-GPU API gate."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

BASE = "http://127.0.0.1:8010"
REPO = "example/widgets"
QUERY = "widget cache is not cleared"


def _json_request(
    path: str, payload: dict[str, object] | None = None
) -> tuple[int, dict[str, Any]]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        BASE + path,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def _wait_ready(timeout: float = 180.0) -> tuple[float, dict[str, Any]]:
    started = time.perf_counter()
    last: dict[str, Any] = {}
    while time.perf_counter() - started < timeout:
        status, last = _json_request("/health/ready")
        if status == 200 and last.get("ready") is True:
            return time.perf_counter() - started, last
        time.sleep(0.5)
    raise SystemExit(f"API did not become ready: {json.dumps(last, sort_keys=True)}")


def _search(extra: dict[str, object]) -> dict[str, object]:
    payload = {"repository": REPO, "query": QUERY, "limit": 5, **extra}
    status, body = _json_request("/api/v1/search", payload)
    if status != 200:
        raise SystemExit(f"search failed: HTTP {status}: {json.dumps(body, sort_keys=True)}")
    use = body["retriever"]
    return {
        "status": status,
        "requested": use["requested"],
        "used": use["used"],
        "fallback_reason": use["fallback_reason"],
        "result_count": len(body["results"]),
        "ranks": [item["rank"] for item in body["results"]],
        "is_fixture": body["is_fixture"],
        "total_ms": body["timing"]["total_ms"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ready_seconds, ready = _wait_ready()
    checks = {
        "dense": _search({"retriever": "dense"}),
        "bm25": _search({"retriever": "bm25"}),
        "default": _search({}),
    }
    if checks["dense"]["used"] != "dense" or checks["dense"]["result_count"] == 0:
        raise SystemExit("dense search did not answer from the dense retriever")
    if checks["bm25"]["used"] != "bm25" or checks["bm25"]["result_count"] == 0:
        raise SystemExit("BM25 search did not answer from BM25")
    if checks["default"]["used"] != "dense":
        raise SystemExit("default request did not use the dense harness default")
    output = {
        "ready_seconds": round(ready_seconds, 3),
        "ready": ready,
        "checks": checks,
        "query_sha256": __import__("hashlib").sha256(QUERY.encode()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
