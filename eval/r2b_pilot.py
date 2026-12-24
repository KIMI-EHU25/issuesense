"""R2b D4 device/ranking pilot. Numeric evidence only; never a retrieval score."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import resource
import time
from pathlib import Path

import numpy as np

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.embeddings.registry import MODEL_SPECS
from issuesense.embeddings.runtime import ModelRuntime, load_runtime
from issuesense.embeddings.texts import (
    all_document_texts,
    all_r2b_texts,
    creation_query_text,
    document_text_at,
)
from issuesense.evaluation.corpus import load_corpus
from issuesense.evaluation.dataset import load_dataset

SEED = 20261224
GROUP_LIMITS = (128, 512, 2048)
GROUP_NAMES = ("short", "medium", "long", "cut")
BATCH_512 = {"short": 64, "medium": 32, "long": 32, "cut": 32}
BATCH_2048 = {"long": 8, "cut": 8}


def group_name(length: int) -> str:
    if length <= 128:
        return "short"
    if length <= 512:
        return "medium"
    if length <= 2048:
        return "long"
    return "cut"


def group_counts(lengths: np.ndarray) -> dict[str, int]:
    return {
        name: int(sum(group_name(int(value)) == name for value in lengths)) for name in GROUP_NAMES
    }


def stats(lengths: np.ndarray) -> dict[str, float | int]:
    return {
        "n": len(lengths),
        "p50": int(np.percentile(lengths, 50)),
        "p90": int(np.percentile(lengths, 90)),
        "p95": int(np.percentile(lengths, 95)),
        "max": int(lengths.max()),
        "cut_at_512": round(float((lengths > 512).mean()), 4),
        "cut_at_2048": round(float((lengths > 2048).mean()), 4),
    }


def embed_sorted(
    runtime: ModelRuntime,
    texts: list[str],
    lengths: np.ndarray,
    *,
    budget: int,
    batch_size: int,
) -> np.ndarray:
    order = np.argsort(lengths, kind="stable")
    out = np.empty((len(texts), runtime.spec.dimensions), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        vectors = runtime.embed(
            [texts[int(index)] for index in indices], budget=budget, batch_size=batch_size
        )
        out[indices] = vectors
    return out


def group_vecs(
    runtime: ModelRuntime,
    texts: list[str],
    lengths: np.ndarray,
    group: str,
    *,
    budget: int,
    batch_size: int,
) -> tuple[np.ndarray, int]:
    indices = np.asarray(
        [index for index, length in enumerate(lengths) if group_name(int(length)) == group],
        dtype=np.int64,
    )
    order = indices[np.argsort(lengths[indices], kind="stable")]
    ordered_texts = [texts[int(index)] for index in order]
    started = time.perf_counter()
    vectors = runtime.embed(ordered_texts, budget=budget, batch_size=batch_size)
    seconds = time.perf_counter() - started
    # Caller only needs a count and a throughput; do not retain these vectors.
    del vectors
    return np.asarray([seconds, len(order)]), len(order)


def select_pilot(doc_texts: tuple[str, ...], lengths: np.ndarray) -> list[int]:
    rng = random.Random(SEED)
    selected: list[int] = []
    for name in GROUP_NAMES:
        candidates = [
            index for index, length in enumerate(lengths) if group_name(int(length)) == name
        ]
        selected.extend(rng.sample(candidates, 50))
    return selected


def digest_for_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def top10(scores: np.ndarray, digests: list[str]) -> list[str]:
    rounded = np.round(scores, 6)
    order = sorted(range(len(digests)), key=lambda i: (-float(rounded[i]), digests[i]))[:10]
    return [digests[i] for i in order]


def embed_matrix(
    runtime: ModelRuntime, texts: list[str], lengths: np.ndarray
) -> dict[int, np.ndarray]:
    """Vectors for both budgets; >512 texts alone pay for a 2,048 pass."""

    v512 = embed_sorted(runtime, texts, lengths, budget=512, batch_size=32)
    v2048 = v512.copy()
    longer = [index for index, length in enumerate(lengths) if int(length) > 512]
    ordered = sorted(longer, key=lambda index: int(lengths[index]))
    for start in range(0, len(ordered), 8):
        batch = ordered[start : start + 8]
        v2048[batch] = runtime.embed([texts[index] for index in batch], budget=2048, batch_size=8)
    return {512: v512, 2048: v2048}


def compare_rankings(
    cpu_scores: dict[int, np.ndarray],
    mps_scores: dict[int, np.ndarray],
    *,
    digests: list[str],
    query_keys: list[tuple[str, int]],
) -> dict[str, dict[str, object]]:
    def compare_one(budget: int) -> dict[str, object]:
        cpu = cpu_scores[budget]
        mps = mps_scores[budget]
        changed: list[dict[str, object]] = []
        score_max = float(np.max(np.abs(cpu - mps)))
        closest: list[dict[str, object]] = []
        for row, key in enumerate(query_keys):
            cpu_scores_row = cpu[row]
            cpu_top = top10(cpu_scores_row, digests)
            mps_top = top10(mps[row], digests)
            order_cpu = sorted(
                range(len(digests)),
                key=lambda i: (-float(np.round(cpu_scores_row[i], 6)), digests[i]),
            )
            rounded = np.round(cpu_scores_row[order_cpu[:10]], 6).astype(float)
            gap = float(np.min(np.abs(np.diff(rounded)))) if len(rounded) > 1 else 0.0
            if cpu_top != mps_top:
                changed.append({"query": list(key), "cpu_top": cpu_top, "mps_top": mps_top})
            closest.append({"query": list(key), "gap": gap, "top10_changed": cpu_top != mps_top})
        closest.sort(key=lambda item: (float(item["gap"]), str(item["query"])))
        return {
            "queries": len(query_keys),
            "changed_top10_count": len(changed),
            "changed_top10": changed,
            "max_abs_score_difference": score_max,
            "closest_ten": closest[:10],
        }

    return {str(budget): compare_one(budget) for budget in (512, 2048)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("granite", "gte"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = MODEL_SPECS[args.model]
    engine = make_engine(load_settings().evaluation_database_url)
    dataset = load_dataset(Path("eval/datasets/dev-v1.json"))
    corpora = {slug: load_corpus(engine, slug) for slug in sorted(dataset.repositories)}
    doc_texts = all_document_texts(corpora.values())
    all_texts = list(all_r2b_texts(dataset, corpora).values())
    engine.dispose()

    cpu = load_runtime(spec, device="cpu")
    lengths_docs = cpu.token_lengths(list(doc_texts))
    lengths_all = cpu.token_lengths(all_texts)
    sample = select_pilot(doc_texts, lengths_docs)
    sample_texts = [doc_texts[index] for index in sample]
    sample_lengths = lengths_docs[sample]
    sample_groups = group_counts(sample_lengths)
    if sample_groups != {name: 50 for name in GROUP_NAMES}:
        raise RuntimeError("pilot sample is not 50 per group")
    cpu_2048 = cpu.embed(sample_texts, budget=2048, batch_size=1)

    # Ranking pool and 100 title queries (device agreement only; no candidate filter).
    rng_docs = random.Random(SEED)
    sampled_docs = rng_docs.sample(list(doc_texts), 2000)
    query_sorted = sorted(dataset.queries, key=lambda query: (query.repository, query.number))
    selected_queries = random.Random(SEED).sample(query_sorted, 100)
    correct_texts: set[str] = set()
    query_texts: list[str] = []
    query_keys: list[tuple[str, int]] = []
    for query in selected_queries:
        query_issue = corpora[query.repository].by_number[query.number]
        query_texts.append(creation_query_text(query_issue, "title"))
        query_keys.append((query.repository, query.number))
        for number in query.earlier_cluster_members:
            answer_issue = corpora[query.repository].by_number[number]
            text = document_text_at(answer_issue, query_issue.created_at)
            if text:
                correct_texts.add(text)
    pool = sorted(set(sampled_docs) | correct_texts)
    pool_lengths = cpu.token_lengths(pool)
    query_lengths = cpu.token_lengths(query_texts)

    cpu_pool_vectors = embed_matrix(cpu, pool, pool_lengths)
    cpu_query_vectors = embed_matrix(cpu, query_texts, query_lengths)
    cpu_scores = {
        budget: cpu_query_vectors[budget] @ cpu_pool_vectors[budget].T for budget in (512, 2048)
    }
    cpu_load_seconds = cpu.load_seconds
    del cpu
    mps = load_runtime(spec, device="mps")
    mps_2048 = mps.embed(sample_texts, budget=2048, batch_size=1)
    cos = np.sum(cpu_2048 * mps_2048, axis=1)
    per_group_cos: dict[str, float] = {}
    for name in GROUP_NAMES:
        mask = np.asarray([group_name(int(length)) == name for length in sample_lengths])
        per_group_cos[name] = float(np.min(cos[mask]))

    # Padded batch comparison (MPS; 2048 budget, batches of 8 sorted by length).
    padded = embed_sorted(mps, sample_texts, sample_lengths, budget=2048, batch_size=8)
    alone_batch_cos = np.sum(mps_2048 * padded, axis=1)

    # Speed by token-length group and setting (MPS).
    speed: dict[str, dict[str, object]] = {}
    for budget in (512, 2048):
        counts_by_group: dict[str, int] = {}
        seconds_by_group: dict[str, float] = {}
        batches: dict[str, int] = {}
        for name in GROUP_NAMES:
            if budget == 2048 and name in ("short", "medium"):
                continue
            batch = BATCH_512[name] if budget == 512 else BATCH_2048[name]
            values, count = group_vecs(
                mps, sample_texts, sample_lengths, name, budget=budget, batch_size=batch
            )
            counts_by_group[name] = count
            seconds_by_group[name] = float(values[0])
            batches[name] = batch
        speed[str(budget)] = {
            "counts_by_group": counts_by_group,
            "seconds_by_group": seconds_by_group,
            "texts_per_s_by_group": {
                name: round(count / seconds_by_group[name], 2)
                for name, count in counts_by_group.items()
            },
            "batch_sizes": batches,
        }

    # Ranking agreement: the same calls on both devices; a ranking is a list of
    # text digests and is compared after 6-decimal rounding + digest tie break.
    mps_pool_vectors = embed_matrix(mps, pool, pool_lengths)
    mps_query_vectors = embed_matrix(mps, query_texts, query_lengths)
    mps_scores = {
        budget: mps_query_vectors[budget] @ mps_pool_vectors[budget].T for budget in (512, 2048)
    }
    ranking = compare_rankings(
        cpu_scores,
        mps_scores,
        digests=[digest_for_text(text) for text in pool],
        query_keys=query_keys,
    )

    # Expected full time using the full 33,424-text set and measured MPS rates.
    full_counts = group_counts(lengths_all)
    expected: dict[str, object] = {"counts": full_counts}
    for budget in (512, 2048):
        total = 0.0
        for name in GROUP_NAMES:
            if budget == 2048 and name in ("short", "medium"):
                continue
            rate = float(speed[str(budget)]["texts_per_s_by_group"][name])
            total += full_counts[name] / rate
        expected[str(budget)] = {
            "minutes": round(total / 60, 2),
            "seconds": round(total, 2),
            "storage_mb": round(len(all_texts) * spec.dimensions * 4 / 1_000_000, 1),
        }
    expected["total_minutes"] = round(
        float(expected["512"]["minutes"]) + float(expected["2048"]["minutes"]), 2
    )
    output = {
        "model": args.model,
        "seed": SEED,
        "sample_count": len(sample_texts),
        "sample_groups": sample_groups,
        "document_texts": len(doc_texts),
        "all_texts": len(all_texts),
        "lengths_document_texts": stats(lengths_docs),
        "lengths_all_texts": stats(lengths_all),
        "loading_seconds": {"cpu": cpu_load_seconds, "mps": mps.load_seconds},
        "memory": {
            "process_peak_rss_gb": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2
            ),
            "mps_driver_gb": round(__import__("torch").mps.driver_allocated_memory() / 1e9, 2),
        },
        "mps_vs_cpu": {
            "budget": 2048,
            "n": len(sample_texts),
            "min_cosine": float(cos.min()),
            "all": bool(np.all(cos >= 0.999)),
            "per_group_min_cosine": per_group_cos,
        },
        "alone_vs_padded_batch": {
            "budget": 2048,
            "batch_size": 8,
            "n": len(sample_texts),
            "min_cosine": float(alone_batch_cos.min()),
            "all": bool(np.all(alone_batch_cos >= 0.9999)),
        },
        "speed_mps": speed,
        "ranking": ranking,
        "expected_from_sample": expected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
