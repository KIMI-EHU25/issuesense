"""Run the local IssueSense page and API on 127.0.0.1:8010."""

from __future__ import annotations

import logging

import uvicorn
from fastapi import FastAPI

from issuesense.api.app import create_app
from issuesense.config import Settings, load_settings
from issuesense.db import make_engine
from issuesense.evidence.provider import StoredEvidenceProvider

HOST = "127.0.0.1"
PORT = 8010


def build_application(settings: Settings) -> FastAPI:
    """The real application: stored issues, stored evidence and the BM25 index."""

    engine = make_engine(settings.database_url)
    return create_app(settings, engine=engine, evidence_provider=StoredEvidenceProvider(engine))


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    uvicorn.run(
        build_application(load_settings()),
        host=HOST,
        port=PORT,
        access_log=False,
        log_level="warning",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
