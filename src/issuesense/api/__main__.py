"""Run the local IssueSense page and API on 127.0.0.1:8010."""

from __future__ import annotations

import logging

import uvicorn
from fastapi import FastAPI

from issuesense.api.app import create_app
from issuesense.config import Settings, load_settings
from issuesense.contracts import Retriever, RetrieverName
from issuesense.db import make_engine
from issuesense.embeddings.registry import DENSE_SETTINGS
from issuesense.evidence.provider import StoredEvidenceProvider
from issuesense.retrieval.bm25 import BM25Retriever
from issuesense.retrieval.dense import DenseRetriever
from issuesense.safe_output import run_safely

HOST = "127.0.0.1"
PORT = 8010
RELEASE_DENSE_SETTING = DENSE_SETTINGS[1]


def build_application(settings: Settings) -> FastAPI:
    """The real application: stored issues, stored evidence, both search methods.

    Semantic Search is the default. While its model or index is missing, the
    search service answers with BM25 and names the replacement.
    """

    engine = make_engine(settings.database_url)
    retrievers: dict[RetrieverName, Retriever] = {
        RetrieverName.DENSE: DenseRetriever(engine, RELEASE_DENSE_SETTING),
        RetrieverName.BM25: BM25Retriever(engine),
    }
    return create_app(
        settings,
        engine=engine,
        retrievers=retrievers,
        default_retriever=RetrieverName.DENSE,
        evidence_provider=StoredEvidenceProvider(engine),
    )


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    application = build_application(load_settings())
    print(f"Open http://{HOST}:{PORT}/ in a browser. Press Ctrl+C to stop.", flush=True)
    uvicorn.run(
        application,
        host=HOST,
        port=PORT,
        access_log=False,
        log_level="warning",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_safely(main))
