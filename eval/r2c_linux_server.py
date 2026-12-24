"""Start the API with both R2c retrievers registered and dense as default.

This is the P4b Linux gate harness. The public ``issuesense.api.__main__``
still registers only BM25; the shared API wiring needs a Manager-owned change
to make dense the release default. Everything below uses the existing
``create_app`` injection point and the production API routes/middleware.
"""

from __future__ import annotations

import logging

import uvicorn

from issuesense.api.app import create_app
from issuesense.config import load_settings
from issuesense.contracts import Retriever, RetrieverName
from issuesense.db import make_engine
from issuesense.embeddings.registry import DENSE_SETTINGS
from issuesense.evidence.provider import StoredEvidenceProvider
from issuesense.retrieval.bm25 import BM25Retriever
from issuesense.retrieval.dense import DenseRetriever


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    settings = load_settings()
    engine = make_engine(settings.database_url)
    retrievers: dict[RetrieverName, Retriever] = {
        RetrieverName.BM25: BM25Retriever(engine),
        RetrieverName.DENSE: DenseRetriever(engine, DENSE_SETTINGS[1]),
    }
    app = create_app(
        settings,
        engine=engine,
        retrievers=retrievers,
        default_retriever=RetrieverName.DENSE,
        evidence_provider=StoredEvidenceProvider(engine),
    )
    uvicorn.run(app, host="127.0.0.1", port=8010, access_log=False, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
