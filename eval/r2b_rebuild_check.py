"""Build every dense index twice from stored vectors and compare rankings."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.embeddings.index import (
    DenseIndex,
    build_dense_index,
    dense_index_config,
    index_directory,
    load_dense_index,
)
from issuesense.embeddings.registry import DENSE_SETTINGS, MODEL_SPECS
from issuesense.embeddings.texts import all_r2b_texts
from issuesense.evaluation.corpus import load_corpus
from issuesense.evaluation.dataset import load_dataset
from issuesense.evaluation.r2b import dense_outcomes

INDEX_ROOT = Path("data/embeddings")


def _manifest_hash(root: Path, index: DenseIndex) -> str:
    path = index_directory(root, index.config) / "manifest.json"
    return str(json.loads(path.read_text())["vector_sha256"])


def main() -> int:
    dataset = load_dataset(Path("eval/datasets/dev-v1.json"))
    engine = make_engine(load_settings().evaluation_database_url)
    corpora = {repo: load_corpus(engine, repo) for repo in sorted(dataset.repositories)}
    engine.dispose()
    texts = all_r2b_texts(dataset, corpora)
    originals: dict[int, DenseIndex] = {}
    for setting in DENSE_SETTINGS:
        config = dense_index_config(setting, MODEL_SPECS[setting.model])
        originals[setting.index] = load_dense_index(INDEX_ROOT, config)

    checks: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="rebuild-check-", dir="runs/r2b") as temp:
        first_root = Path(temp) / "first"
        second_root = Path(temp) / "second"
        for setting in DENSE_SETTINGS:
            original = originals[setting.index]
            config = original.config
            original_rows = {digest: row for row, digest in enumerate(original.text_digests)}

            def never_embed(batch: object) -> np.ndarray:
                raise RuntimeError("precomputed digests should cover every text")

            rebuilt = []
            for root in (first_root, second_root):
                rebuilt.append(
                    build_dense_index(
                        root,
                        config,
                        texts,
                        never_embed,
                        precomputed=original,
                        precomputed_digests=set(original.text_digests),
                        sort_key=original_rows.__getitem__,
                    )
                )
            _base_outcomes, base_tops = dense_outcomes(corpora, dataset, {setting.index: original})
            result = True
            for candidate in rebuilt:
                _out, tops = dense_outcomes(corpora, dataset, {setting.index: candidate})
                if (
                    tops != base_tops
                    or not np.array_equal(candidate.vectors, original.vectors)
                    or _manifest_hash(first_root, candidate)
                    != _manifest_hash(second_root, candidate)
                    or _manifest_hash(first_root, candidate) != _manifest_hash(INDEX_ROOT, original)
                ):
                    result = False
                    break
            hash_value = _manifest_hash(first_root, rebuilt[0])
            checks.append(
                {
                    "dense_setting_index": setting.index,
                    "index_key": original.index_key,
                    "vector_sha256": hash_value,
                    "two_rebuilds_identical": bool(result),
                    "ranking_top100_identical_to_original": bool(result),
                    "text_count": len(original.text_digests),
                    "dimensions": int(config["dimensions"]),
                }
            )
    output = {"passed": all(item["two_rebuilds_identical"] for item in checks), "checks": checks}
    Path("runs/r2b/index-rebuild-check.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0 if output["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
