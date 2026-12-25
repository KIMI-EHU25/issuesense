"""Freeze records name a commit, so their tests need a Git checkout without open changes."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CODE = ("src", "eval", "migrations", "pyproject.toml", "uv.lock")


def _reason() -> str:
    if not (ROOT / ".git").exists():
        return "freeze records can only be checked inside a Git checkout"
    status = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--", *CODE],
        capture_output=True,
        text=True,
    )
    if status.returncode != 0:
        return "freeze records can only be checked inside a Git checkout"
    if status.stdout.strip():
        return "freeze records need code without open changes; commit first"
    return ""


clean_checkout_only = pytest.mark.skipif(bool(_reason()), reason=_reason() or "clean")
