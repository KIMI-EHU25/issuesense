"""Compare two deterministic R2c embedding files by cosine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

import numpy as np


def cosine(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    numerator = np.sum(left * right, axis=1)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    return cast(np.ndarray, numerator / denominator)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    left = np.load(args.left)
    right = np.load(args.right)
    assert left["vectors"].shape == right["vectors"].shape == (50, 384)
    assert list(left["text_sha256"]) == list(right["text_sha256"])
    assert np.array_equal(left["text_lengths"], right["text_lengths"])
    values = cosine(left["vectors"], right["vectors"])
    result = {
        "n": 50,
        "dimensions": 384,
        "min_cosine": float(values.min()),
        "mean_cosine": float(values.mean()),
        "max_cosine": float(values.max()),
        "threshold": 0.999,
        "passed": bool(values.min() >= 0.999),
        "same_text_hashes": True,
        "left": str(args.left),
        "right": str(args.right),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
