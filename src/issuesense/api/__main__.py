"""Run the local IssueSense page and API on 127.0.0.1:8010."""

from __future__ import annotations

import logging

import uvicorn

from issuesense.api.app import create_app
from issuesense.config import load_settings

HOST = "127.0.0.1"
PORT = 8010


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    application = create_app(load_settings())
    uvicorn.run(
        application,
        host=HOST,
        port=PORT,
        access_log=False,
        log_level="warning",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
