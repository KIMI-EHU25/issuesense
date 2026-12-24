"""Fixed long-error query selection rules (patterns are documented pre-run)."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from issuesense.evaluation.corpus import RepositoryCorpus
from issuesense.evaluation.dataset import EvaluationDataset
from issuesense.evaluation.tokenizer import tokenizer

LONG_ERROR_MIN_LENGTH = 256
LONG_ERROR_LIMIT = 50

ERROR_PATTERNS = (
    re.compile(r"(?i)\btraceback\b"),
    re.compile(r"(?i)\berror\s*:"),
    re.compile(r"\b[A-Za-z_][A-Za-z0-9_.]*?(?:Error|Exception)\b"),
    re.compile(r"(?i)\bfailed\s+to\b"),
    re.compile(r"(?i)\bpanicked\s+at\b"),
    re.compile(r"(?i)\bexit\s+code\b"),
)

_OPEN_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


@dataclass(frozen=True)
class LongErrorQuery:
    repository: str
    number: int
    cluster_id: int
    earlier_cluster_members: tuple[int, ...]
    direct_target: int
    direct_target_earlier: bool
    text: str


@dataclass(frozen=True)
class LongErrorSelection:
    queries: tuple[LongErrorQuery, ...]
    eligible_by_repository: dict[str, int]
    selected_by_repository: dict[str, int]
    no_body_by_repository: dict[str, int]
    first_pattern_by_repository: dict[str, int]
    too_short_by_repository: dict[str, int]
    cap_applied: bool
    cap_original_total: int


def fenced_blocks(body: str) -> Iterator[str]:
    lines = body.splitlines(keepends=True)
    index = 0
    while index < len(lines):
        opening = _OPEN_FENCE.match(lines[index].rstrip("\r\n"))
        if opening is None:
            index += 1
            continue
        fence = opening.group(1)
        if fence[0] == "`" and "`" in opening.group(2):
            index += 1
            continue
        closing = re.compile(
            r"^ {0,3}" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}[ \t]*$"
        )
        index += 1
        block_lines: list[str] = []
        while index < len(lines):
            line = lines[index].rstrip("\r\n")
            if closing.fullmatch(line):
                index += 1
                break
            block_lines.append(lines[index])
            index += 1
        yield "".join(block_lines)


def first_pattern_block(body: str) -> str | None:
    for block in fenced_blocks(body):
        cleaned = tokenizer("B").clean(block).strip()
        if any(pattern.search(cleaned) for pattern in ERROR_PATTERNS):
            return cleaned
    return None


def long_error_block(body: str) -> str | None:
    block = first_pattern_block(body)
    if block is None or len(block) <= LONG_ERROR_MIN_LENGTH:
        return None
    return block


def select_long_error_queries(
    dataset: EvaluationDataset, corpora: dict[str, RepositoryCorpus]
) -> LongErrorSelection:
    eligible: dict[str, int] = {}
    no_body: dict[str, int] = {}
    first_pattern: dict[str, int] = {}
    too_short: dict[str, int] = {}
    selected: list[LongErrorQuery] = []
    for repository in sorted(dataset.repositories):
        queries = [query for query in dataset.queries if query.repository == repository]
        eligible[repository] = len(queries)
        no_body[repository] = 0
        first_pattern[repository] = 0
        too_short[repository] = 0
        corpus = corpora[repository]
        for query in sorted(queries, key=lambda item: item.number):
            issue = corpus.by_number[query.number]
            body_state = issue.creation_state("body")
            if body_state is None or body_state.is_gap or body_state.text is None:
                no_body[repository] += 1
                continue
            block = first_pattern_block(body_state.text)
            if block is None:
                continue
            first_pattern[repository] += 1
            if len(block) <= LONG_ERROR_MIN_LENGTH:
                too_short[repository] += 1
                continue
            selected.append(
                LongErrorQuery(
                    repository=repository,
                    number=query.number,
                    cluster_id=query.cluster_id,
                    earlier_cluster_members=query.earlier_cluster_members,
                    direct_target=query.direct_target,
                    direct_target_earlier=query.direct_target_earlier,
                    text=block,
                )
            )
    selected.sort(key=lambda query: (query.repository, query.number))
    original_total = len(selected)
    cap_applied = original_total > LONG_ERROR_LIMIT
    if cap_applied:
        selected = selected[:LONG_ERROR_LIMIT]
    counts = {repository: 0 for repository in sorted(dataset.repositories)}
    for selected_query in selected:
        counts[selected_query.repository] += 1
    return LongErrorSelection(
        queries=tuple(selected),
        eligible_by_repository=eligible,
        selected_by_repository=counts,
        no_body_by_repository=no_body,
        first_pattern_by_repository=first_pattern,
        too_short_by_repository=too_short,
        cap_applied=cap_applied,
        cap_original_total=original_total,
    )
