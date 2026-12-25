"""Guard the public wording against internal roles, folders and round labels."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCANNED_PATHS = (
    ROOT / "README.md",
    ROOT / "docs",
    ROOT / "src",
    ROOT / "frontend" / "src",
)
BUILT_ASSETS = ROOT / "src" / "issuesense" / "api" / "static"

# A round name as a word of its own: R0..R9, optionally one lower-case letter
# and digit (R2a, R2a1), or a dotted/underscored sub-round (R3.2, R3_2).
ROUND_NAME = re.compile(
    r"(?<![A-Za-z0-9_])R[0-9](?:[a-z][0-9]?|[._][0-9])?(?![A-Za-z0-9_])"
)
ROLE_WORD = re.compile(r"\b(?:Worker|Manager|Advisor|Product Owner)s?\b")
PRIVATE_FOLDER = re.compile(r"\.private")
ASSIGNMENT = re.compile(r"\bassignment\b")
WORDS = (
    ("role word", ROLE_WORD),
    ("private folder", PRIVATE_FOLDER),
    ("assignment wording", ASSIGNMENT),
    ("round name", ROUND_NAME),
)

# mypy's diagnostic code ``# type: ignore[assignment]`` is a code identifier,
# not the assignment wording about which this test is concerned.
MYPY_ASSIGNMENT = "# type: ignore[assignment]"


def _scanned_files() -> list[Path]:
    files: list[Path] = []
    for path in SCANNED_PATHS:
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(
                candidate
                for candidate in path.rglob("*")
                if candidate.is_file() and not candidate.is_relative_to(BUILT_ASSETS)
            )
    return files


def test_public_wording_has_no_internal_names() -> None:
    findings: list[str] = []
    checked = 0
    for path in _scanned_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:  # a screenshot or other binary file
            continue
        checked += 1
        relative = path.relative_to(ROOT).as_posix()
        for number, line in enumerate(text.splitlines(), start=1):
            line = line.replace(MYPY_ASSIGNMENT, "")
            for label, pattern in WORDS:
                match = pattern.search(line)
                if match:
                    findings.append(f"{relative}:{number}: {label}: {match.group(0)!r}")

    assert checked >= 40  # the fixed directories were actually inspected
    assert findings == [], "\n".join(findings)
