"""Local configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

from issuesense.errors import ConfigurationError

_REPO_SLUG = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_DEFAULT_ALLOWLIST = ("astral-sh/uv",)
_DEFAULT_OVERLAP_SECONDS = 300
_TEST_DATABASE_NAME = "issuesense_test"
_DEFAULT_EVALUATION_DATABASE_NAME = "issuesense_eval"


@dataclass(frozen=True)
class Settings:
    database_url: str = field(repr=False)
    test_database_url: str = field(repr=False)
    allowed_repositories: tuple[str, ...]
    incremental_overlap_seconds: int
    evaluation_database_url: str = field(default="", repr=False)

    @classmethod
    def from_environ(cls, values: Mapping[str, str]) -> Settings:
        database_url = values.get("ISSUESENSE_DATABASE_URL", "").strip()
        test_database_url = values.get("ISSUESENSE_TEST_DATABASE_URL", "").strip()
        if not database_url or not test_database_url:
            password = values.get("ISSUESENSE_DB_PASSWORD", "")
            if not password:
                raise ConfigurationError(
                    "ISSUESENSE_DB_PASSWORD is required; copy .env.example to .env"
                )
            user = values.get("ISSUESENSE_DB_USER", "issuesense")
            host = values.get("ISSUESENSE_DB_HOST", "127.0.0.1")
            port = _parse_port(values.get("ISSUESENSE_DB_PORT", "55432"))
            name = values.get("ISSUESENSE_DB_NAME", "issuesense")
            if database_url == "":
                database_url = _build_database_url(
                    user=user,
                    password=password,
                    host=host,
                    port=port,
                    database=name,
                )
            if test_database_url == "":
                test_database_url = _build_database_url(
                    user=user,
                    password=password,
                    host=host,
                    port=port,
                    database=_TEST_DATABASE_NAME,
                )

        allowed = _parse_allowlist(values.get("ISSUESENSE_ALLOWED_REPOSITORIES", ""))
        overlap = _parse_non_negative_int(
            "ISSUESENSE_INCREMENTAL_OVERLAP_SECONDS",
            values.get("ISSUESENSE_INCREMENTAL_OVERLAP_SECONDS", str(_DEFAULT_OVERLAP_SECONDS)),
        )
        evaluation_database_url = values.get("ISSUESENSE_EVAL_DATABASE_URL", "").strip()
        if not evaluation_database_url:
            evaluation_database_name = (
                values.get("ISSUESENSE_EVAL_DB_NAME", "").strip()
                or _DEFAULT_EVALUATION_DATABASE_NAME
            )
            evaluation_database_url = _replace_database_name(database_url, evaluation_database_name)
        return cls(
            database_url=database_url,
            test_database_url=test_database_url,
            allowed_repositories=allowed,
            incremental_overlap_seconds=overlap,
            evaluation_database_url=evaluation_database_url,
        )

    def repository_is_allowed(self, slug: str) -> bool:
        return slug.lower() in self.allowed_repositories


def load_settings(env_file: Path | None = None) -> Settings:
    """Read .env without overriding variables already present in the process."""

    path = env_file if env_file is not None else Path.cwd() / ".env"
    file_values = parse_dotenv(path) if path.exists() else {}
    values = {**file_values, **os.environ}
    return Settings.from_environ(values)


def parse_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            raise ConfigurationError(f"Malformed .env assignment on line {line_number}")
        key, raw_value = stripped.split("=", 1)
        key = key.strip()
        if not key:
            raise ConfigurationError(f"Malformed .env assignment on line {line_number}")
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        values[key] = value
    return values


def parse_repository_slug(slug: str) -> tuple[str, str]:
    if not _REPO_SLUG.fullmatch(slug):
        raise ConfigurationError("Repository must be a GitHub owner/name slug")
    owner, name = slug.split("/", 1)
    return owner, name


def _parse_allowlist(raw: str) -> tuple[str, ...]:
    if not raw.strip():
        return _DEFAULT_ALLOWLIST
    allowed = tuple(item.strip().lower() for item in raw.split(",") if item.strip())
    if not allowed:
        raise ConfigurationError("ISSUESENSE_ALLOWED_REPOSITORIES must not be empty")
    for slug in allowed:
        parse_repository_slug(slug)
    return allowed


def _parse_port(raw: str) -> int:
    try:
        port = int(raw)
    except ValueError as exc:
        raise ConfigurationError("ISSUESENSE_DB_PORT must be an integer") from exc
    if not 1 <= port <= 65535:
        raise ConfigurationError("ISSUESENSE_DB_PORT must be between 1 and 65535")
    return port


def _parse_non_negative_int(name: str, raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer") from exc
    if value < 0:
        raise ConfigurationError(f"{name} must not be negative")
    return value


def _build_database_url(
    *,
    user: str,
    password: str,
    host: str,
    port: int,
    database: str,
) -> str:
    quoted_user = quote(user, safe="")
    quoted_password = quote(password, safe="")
    quoted_database = quote(database, safe="")
    return f"postgresql+pg8000://{quoted_user}:{quoted_password}@{host}:{port}/{quoted_database}"


def _replace_database_name(url: str, database: str) -> str:
    parts = urlsplit(url)
    return urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            f"/{quote(database, safe='')}",
            parts.query,
            parts.fragment,
        )
    )
