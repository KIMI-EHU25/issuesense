"""Embed only new-history dense digests and write an augmented rehearsal index copy."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from r6_db import require_r6_database

from issuesense.config import load_settings
from issuesense.db import make_engine
from issuesense.embeddings.index import (
    MANIFEST_NAME,
    dense_index_config,
    index_key_for_config,
    load_dense_index,
)
from issuesense.embeddings.registry import DENSE_SETTINGS
from issuesense.embeddings.runtime import load_runtime
from issuesense.embeddings.texts import creation_query_text, document_text_at, text_digest
from issuesense.evaluation.corpus import load_corpus
from issuesense.evaluation.dataset import load_dataset
from issuesense.evaluation.r2b import _timeline, candidate_dense_documents


def needed_texts(dataset_path: Path, confirmations: dict[str, str]) -> dict[str, str]:
    dataset = load_dataset(dataset_path)
    engine = make_engine(load_settings().evaluation_database_url)
    corpora = {
        slug: load_corpus(engine, slug, history_rule="r6", reference_confirmations=confirmations)
        for slug in dataset.repositories
    }
    engine.dispose()
    docs = candidate_dense_documents(corpora, dataset)
    needed: set[str] = set()
    for mode in ("replay", "snapshot"):
        for query in dataset.queries:
            needed.update(
                into for into in docs[(query.repository, query.number, mode)].digests if into
            )
    for slug in dataset.repositories:
        for form in ("title", "title_body"):
            for query in dataset.queries:
                if query.repository == slug and form in query.eligible_forms:
                    text = creation_query_text(corpora[slug].by_number[query.number], form)
                    if text:
                        needed.add(text_digest(text))
    texts: dict[str, str] = {}
    for _slug, corpus in corpora.items():
        for issue in corpus.issues:
            for moment in _timeline(issue)[0]:
                text = document_text_at(issue, moment)
                if text and text_digest(text) in needed:
                    texts[text_digest(text)] = text
    return texts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("runs/r6-pass2/dataset.json"))
    parser.add_argument("--source-index-root", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--output-index-root", type=Path, default=Path("runs/r6-pass2/index-root"))
    parser.add_argument(
        "--confirmations", type=Path, default=Path("runs/r6-rehearsal/reference-confirmations.json")
    )
    args = parser.parse_args(argv)
    dataset_repositories = sorted(load_dataset(args.dataset).repositories)
    require_r6_database(dataset_repositories)
    payload = json.loads(args.confirmations.read_text())
    confirmations = {
        str(item["old"]): str(item["new"]) for item in payload["confirmations"] if item.get("new")
    }
    texts = needed_texts(args.dataset, confirmations)
    report: dict[str, object] = {}
    for setting in DENSE_SETTINGS:
        if setting.index not in (1, 3):
            continue
        config = dense_index_config(setting, setting.model_spec)
        index_key = index_key_for_config(config)
        source = args.source_index_root / index_key
        destination = args.output_index_root / index_key
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copytree(source, destination)
        current = load_dense_index(args.output_index_root, config)
        missing = sorted(set(texts) - set(current.text_digests))
        if not missing:
            report[str(setting.index)] = {"missing": 0}
            continue
        runtime = load_runtime(setting.model_spec)
        vectors = np.asarray(
            runtime.embed(
                [texts[d] for d in missing], budget=setting.budget, batch_size=len(missing)
            ),
            dtype=np.float32,
        )
        if vectors.shape != (len(missing), setting.model_spec.dimensions):
            raise ValueError("new vectors have the wrong shape")
        combined = np.concatenate([current.vectors, vectors], axis=0).astype(np.float32, copy=False)
        temp = destination / ".vectors-pass2.tmp.npy"
        np.save(temp, combined)
        digest = hashlib.sha256(temp.read_bytes()).hexdigest()
        vector_name = f"vectors-pass2-{digest}.npy"
        temp.replace(destination / vector_name)
        manifest_path = destination / MANIFEST_NAME
        manifest = json.loads(manifest_path.read_text())
        manifest.update(
            {
                "text_count": len(combined),
                "vector_count": len(combined),
                "text_digests": [*current.text_digests, *missing],
                "vector_file": vector_name,
                "vector_sha256": digest,
            }
        )
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        report[str(setting.index)] = {
            "missing": len(missing),
            "digests": missing,
            "vectors": len(combined),
        }
        print(f"index {setting.index}: appended {len(missing)} vectors, total {len(combined)}")
    Path("runs/r6-pass2/new-text-vectors.json").write_text(
        json.dumps({"new_texts": len(texts), "reports": report}, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
