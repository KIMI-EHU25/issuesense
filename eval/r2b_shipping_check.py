"""D11 shipping check: print every condition with exact numbers and verdict."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DENSE = "dense"
HYBRID = "hybrid"


def _difference(panel: dict[str, Any], mode: str, form: str, metric: str) -> dict[str, Any]:
    return panel[mode][form][metric]["difference"]


def _long_error_counts(long_error: dict[str, Any], system: str, mode: str) -> tuple[float, int]:
    pooled = long_error["systems"][system][mode]["pooled"]
    n = int(pooled["n"])
    return float(pooled["hit_at_5"]), n


def _long_error_count(long_error: dict[str, Any], system: str, mode: str) -> int:
    rate, n = _long_error_counts(long_error, system, mode)
    return round(rate * n)


def _status(passed: bool | None) -> str:
    if passed is None:
        return "BLOCKED"
    return "PASS" if passed else "FAIL"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("runs/r2b/results.json"))
    parser.add_argument("--long-error", type=Path, default=Path("runs/r2b/long-error.json"))
    parser.add_argument("--speed", type=Path, default=Path("runs/r2b/speed-mps.json"))
    parser.add_argument("--rebuild", type=Path, default=Path("runs/r2b/index-rebuild-check.json"))
    args = parser.parse_args()
    results = json.loads(args.results.read_text())
    long_error = json.loads(args.long_error.read_text())
    speed = json.loads(args.speed.read_text()) if args.speed.exists() else None
    rebuild = json.loads(args.rebuild.read_text()) if args.rebuild.exists() else None

    checks: dict[str, list[dict[str, Any]]] = {}
    for system in (DENSE, HYBRID):
        panel = results[f"{system}_main_panel"]
        hit5 = _difference(panel, "replay", "title", "hit_at_5")
        pooled = hit5["pooled"]["point"]
        per_repo = {repo: hit5["per_repository"][repo]["point"] for repo in hit5["per_repository"]}
        cond1_ok = pooled >= 0.03 - 1e-12 and all(value >= 0 for value in per_repo.values())
        snap = _difference(panel, "snapshot", "title", "hit_at_5")["pooled"]["point"]
        mrr = _difference(panel, "replay", "title", "mrr_at_10")["pooled"]["point"]
        long_modes = {
            mode: {
                "system_count": _long_error_count(long_error, system, mode),
                "bm25_count": _long_error_count(long_error, "bm25", mode),
                "n": _long_error_counts(long_error, system, mode)[1],
            }
            for mode in ("replay", "snapshot")
        }
        long_ok = all(
            value["system_count"] >= value["bm25_count"] - 2 for value in long_modes.values()
        )
        if speed is None:
            p95 = None
            speed_ok: bool | None = None
        else:
            p95 = float(speed["systems"][system]["all_title_queries"]["p95_ms"])
            speed_ok = p95 < 500.0
        rebuild_ok = None if rebuild is None else bool(rebuild.get("passed", False))
        checks[system] = [
            {
                "condition": 1,
                "name": "Replay Hit@5 pooled >= BM25+0.03 and neither repo lower",
                "value": {"difference_pooled": pooled, "difference_per_repo": per_repo},
                "threshold": {"pooled": 0.03, "per_repo": 0.0},
                "verdict": _status(cond1_ok),
            },
            {
                "condition": 2,
                "name": "Snapshot Hit@5 >= BM25-0.02",
                "value": {"difference_pooled": snap},
                "threshold": -0.02,
                "verdict": _status(snap >= -0.02),
            },
            {
                "condition": 3,
                "name": "Replay MRR@10 >= BM25-0.01",
                "value": {"difference_pooled": mrr},
                "threshold": -0.01,
                "verdict": _status(mrr >= -0.01),
            },
            {
                "condition": 4,
                "name": "Long-error top-5 count >= BM25-2 (final settings)",
                "value": long_modes,
                "threshold": 2,
                "verdict": _status(long_ok),
            },
            {
                "condition": 5,
                "name": "MPS p95 < 500 ms and rebuild gives same ranking",
                "value": {
                    "p95_ms": p95,
                    "speed_device": None if speed is None else speed.get("device"),
                    "rebuild_same_ranking": rebuild_ok,
                },
                "threshold": {"p95_ms": 500.0},
                "verdict": _status(
                    speed_ok is not None and rebuild_ok is not None and speed_ok and rebuild_ok
                ),
            },
        ]
    passed = {
        system: all(item["verdict"] == "PASS" for item in checks[system])
        for system in (DENSE, HYBRID)
    }
    gains = {
        system: _difference(results[f"{system}_main_panel"], "replay", "title", "hit_at_5")[
            "pooled"
        ]["point"]
        for system in (DENSE, HYBRID)
    }
    if not any(passed.values()):
        winner = "bm25"
        decision = "no dense/hybrid system passes; BM25 stays"
    elif passed[DENSE] and passed[HYBRID]:
        if abs(gains[DENSE] - gains[HYBRID]) <= 0.01:
            winner = "dense"
            decision = "both pass and gains are within 1pp; simpler dense wins"
        elif gains[HYBRID] > gains[DENSE]:
            winner = "hybrid"
            decision = "both pass; hybrid gain is >1pp higher"
        else:
            winner = "dense"
            decision = "both pass; dense gain is >1pp higher"
    else:
        winner = DENSE if passed[DENSE] else HYBRID
        decision = f"only {winner} passes"
    output = {
        "checks": checks,
        "passed": passed,
        "gains": gains,
        "winner": winner,
        "decision": decision,
        "condition_4_mode_policy": (
            "requires both Replay and Snapshot to meet the top-5 count threshold "
            "(the long-error result reports both modes per protocol D9)"
        ),
        "duplicate_configurations": [
            "dense_main_panel equals final_dense_vs_bm25_60 (same dense setting 1 and BM25 60)",
            "fixed_hybrid_vs_cross_bm25 equals fixed_hybrid_vs_bm25_60 (both repos chose BM25 60)",
        ],
    }
    Path("runs/r2b/shipping-check.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n"
    )
    for system in (DENSE, HYBRID):
        print(f"\n== {system} ==")
        for item in checks[system]:
            value = json.dumps(item["value"], sort_keys=True)
            print(f"cond {item['condition']} {item['verdict']}: {item['name']} value={value}")
        print("overall", "PASS" if passed[system] else "FAIL")
    print("\nDECISION", winner, "-", decision)
    return 0 if winner != "bm25" else 1


if __name__ == "__main__":
    raise SystemExit(main())
