"""Reproduce the R0 pilot Harness counts with the new tokenizer and bm25s code.

The private R0 data is never committed. Only aggregate counts are printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from issuesense.evaluation.bm25 import BM25Setting, SnapshotIndex
from issuesense.evaluation.tokenizer import tokenizer

EXPECTED = {
    "astral-sh/uv": {"title": 63, "title+body": 54, "queries": 202},
    "astral-sh/ruff": {"title": 80, "title+body": 66, "queries": 225},
}
R0_SETTING = BM25Setting("A", "title_body", 1, 1.2, 0.75)


def run(data_dir: Path) -> dict[str, Any]:
    checksums_ok = _verify_checksums(data_dir)
    results: dict[str, Any] = {"setting": R0_SETTING.as_dict(), "checksums_ok": checksums_ok}
    for repo in ("astral-sh/uv", "astral-sh/ruff"):
        key = repo.replace("/", "_")
        corpus = sorted(
            json.loads((data_dir / f"corpus_{key}.json").read_text()),
            key=lambda item: (item["createdAt"], item["number"]),
        )
        dups = json.loads((data_dir / f"dups_{key}_reason.json").read_text())
        orig = {
            int(number): value
            for number, value in json.loads((data_dir / f"orig_{key}.json").read_text()).items()
        }
        positions = {issue["number"]: position for position, issue in enumerate(corpus)}

        parent: dict[int, int] = {}

        links: dict[int, int] = {}
        for issue in dups:
            for timeline in issue["timelineItems"]["nodes"]:
                target = timeline.get("canonical") or timeline.get("duplicateOf")
                if (
                    target
                    and target.get("number")
                    and target["repository"]["nameWithOwner"].lower() == repo.lower()
                ):
                    links[issue["number"]] = target["number"]
                    parent[_find(parent, issue["number"])] = _find(parent, target["number"])
        members: dict[int, set[int]] = {}
        for number in list(parent):
            members.setdefault(_find(parent, number), set()).add(number)

        index = SnapshotIndex(
            numbers=[issue["number"] for issue in corpus],
            title_tokens=[tokenizer("A").tokenize(issue["title"]) for issue in corpus],
            body_tokens=[tokenizer("A").tokenize(issue["body"] or "") for issue in corpus],
            setting=R0_SETTING,
        )
        counts: dict[str, int] = {}
        query_count: int | None = None
        for form in ("title", "title+body"):
            hits = 0
            seen = 0
            for number, _ in links.items():
                if number not in positions:
                    continue
                position = positions[number]
                correct = {
                    member
                    for member in members[_find(parent, number)]
                    if member in positions
                    and member != number
                    and corpus[positions[member]]["createdAt"] < corpus[position]["createdAt"]
                }
                if not correct:
                    continue
                original = orig[number]
                text = original["title"]
                if form == "title+body":
                    text = text + "\n" + (original["body"] or "")
                scores = np.asarray(
                    index.raw_scores(tokenizer("A").tokenize(text))[:position],
                    dtype=np.float64,
                )
                order = np.argsort(-scores, kind="stable")[:100]
                first = next(
                    (
                        rank
                        for rank, offset in enumerate(order, start=1)
                        if index.numbers[int(offset)] in correct
                    ),
                    None,
                )
                hits += int(first is not None and first <= 5)
                seen += 1
            counts[form] = hits
            if query_count is None:
                query_count = seen
            elif query_count != seen:
                raise AssertionError("R0 query count changed between forms")
        assert query_count is not None
        expected = EXPECTED[repo]
        results[repo] = {
            "queries": query_count,
            "hits_at_5": counts,
            "expected": expected,
            "match": (
                query_count == expected["queries"]
                and counts["title"] == expected["title"]
                and counts["title+body"] == expected["title+body"]
            ),
        }
    return results


def _find(parent: dict[int, int], value: int) -> int:
    parent.setdefault(value, value)
    while parent[value] != value:
        parent[value] = parent[parent[value]]
        value = parent[value]
    return value


def _verify_checksums(data_dir: Path) -> bool:
    expected: dict[str, str] = {}
    for line in (data_dir / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        expected[name] = digest
    for name, digest in expected.items():
        if hashlib.sha256((data_dir / name).read_bytes()).hexdigest() != digest:
            raise AssertionError(f"R0 checksum mismatch: {name}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(".private/research/r0_pilot/data"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = run(args.data_dir)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    for repo in ("astral-sh/uv", "astral-sh/ruff"):
        result = results[repo]
        print(
            f"{repo} queries={result['queries']} "
            f"title={result['hits_at_5']['title']} "
            f"title+body={result['hits_at_5']['title+body']} match={result['match']}"
        )
    if not all(results[repo]["match"] for repo in ("astral-sh/uv", "astral-sh/ruff")):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
