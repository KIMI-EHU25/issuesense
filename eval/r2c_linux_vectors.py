"""Write 50 deterministic synthetic embeddings for the R2c Linux/Mac comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from issuesense.embeddings.registry import DENSE_SETTINGS
from issuesense.embeddings.runtime import load_runtime

WORDS = [
    "widget",
    "cache",
    "index",
    "token",
    "search",
    "build",
    "memory",
    "error",
    "window",
    "request",
    "profile",
    "release",
    "worker",
    "queue",
    "socket",
    "history",
    "parser",
    "query",
    "filter",
    "result",
    "log",
    "report",
    "network",
    "storage",
    "version",
    "upgrade",
    "timeout",
    "retry",
    "stream",
    "package",
    "import",
    "link",
    "issue",
    "thread",
    "cursor",
    "snapshot",
    "runtime",
    "vector",
    "numeric",
    "branch",
    "field",
    "record",
]


def sample_texts() -> list[str]:
    rng = random.Random(20261224)
    texts: list[str] = []
    for number in range(50):
        count = 16 + (number % 7) * 18
        words = " ".join(rng.choice(WORDS) for _ in range(count))
        texts.append(f"Linux gate sample {number}: {words}.")
    return texts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    texts = sample_texts()
    setting = DENSE_SETTINGS[1]
    runtime = load_runtime(setting.model_spec, device=args.device)
    lengths = runtime.token_lengths(texts)
    vectors = runtime.embed(texts, budget=setting.budget, batch_size=8).astype(np.float64)
    hashes = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        vectors=vectors,
        text_sha256=np.asarray(hashes),
        text_lengths=lengths,
    )
    print(
        json.dumps(
            {
                "n": len(texts),
                "dimensions": setting.model_spec.dimensions,
                "model_revision": setting.model_spec.revision,
                "device": args.device,
                "max_tokens": int(lengths.max()),
                "mean_tokens": round(float(lengths.mean()), 2),
                "vectors": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
