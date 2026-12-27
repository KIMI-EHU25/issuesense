"""Failure messages that never contain an input value.

A database driver may quote the value that it refuses, for example an issue
title. Python prints such a message with every traceback. Programs of this
project therefore describe an unexpected failure only by names and codes.
"""

from __future__ import annotations

import re
import sys
import traceback
from collections.abc import Callable
from pathlib import Path

from sqlalchemy.exc import DBAPIError, SQLAlchemyError

from issuesense.errors import IssueSenseError

_SQLSTATE = re.compile(r"[0-9A-Z]{5}")


def database_error_code(exc: BaseException) -> str | None:
    """The five-character PostgreSQL code (SQLSTATE), and nothing else."""

    original = exc.orig if isinstance(exc, DBAPIError) else exc
    details = original.args[0] if original is not None and original.args else None
    code = details.get("C") if isinstance(details, dict) else None
    return code if isinstance(code, str) and _SQLSTATE.fullmatch(code) else None


def error_category(exc: BaseException) -> str:
    """A short name that may be stored and shown."""

    if isinstance(exc, SQLAlchemyError):
        code = database_error_code(exc)
        return f"database_error_{code}" if code else "database_error"
    return "unexpected_error"


def describe_failure(exc: BaseException) -> str:
    """One line for a person. Only our own expected errors keep their text."""

    if isinstance(exc, IssueSenseError):
        return str(exc)
    if isinstance(exc, SQLAlchemyError):
        code = database_error_code(exc)
        suffix = f", SQLSTATE {code}" if code else ""
        return f"database operation failed ({type(exc).__name__}{suffix})"
    frames = traceback.extract_tb(exc.__traceback__)
    place = f" at {Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else ""
    return f"unexpected failure ({type(exc).__name__}{place})"


def run_safely(main: Callable[[], int]) -> int:
    """Run a program; print a described failure instead of a traceback."""

    try:
        return main()
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"error: {describe_failure(exc)}", file=sys.stderr)
        return 1


__all__ = ["database_error_code", "describe_failure", "error_category", "run_safely"]
