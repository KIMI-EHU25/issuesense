import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from sqlalchemy.engine import make_url

from issuesense.config import (
    Settings,
    parse_dotenv,
    parse_repository_slug,
)
from issuesense.db import require_test_database
from issuesense.errors import ConfigurationError


def _settings_env() -> dict[str, str]:
    return {
        "ISSUESENSE_DB_PASSWORD": "local password?",
        "ISSUESENSE_DB_USER": "issuesense",
        "ISSUESENSE_DB_HOST": "127.0.0.1",
        "ISSUESENSE_DB_PORT": "55432",
        "ISSUESENSE_DB_NAME": "issuesense",
        "ISSUESENSE_ALLOWED_REPOSITORIES": "astral-sh/uv",
    }


def test_settings_build_encoded_database_urls_and_hide_them_from_repr() -> None:
    settings = Settings.from_environ(_settings_env())
    database_url = make_url(settings.database_url)
    test_database_url = make_url(settings.test_database_url)
    evaluation_database_url = make_url(settings.evaluation_database_url)
    assert database_url.password == "local password?"
    assert database_url.database == "issuesense"
    assert test_database_url.database == "issuesense_test"
    assert evaluation_database_url.database == "issuesense_eval"
    assert evaluation_database_url.password == "local password?"
    assert database_url.host == "127.0.0.1"
    assert database_url.port == 55432
    assert "local password" not in repr(settings)
    assert "issuesense_test" not in repr(settings)


def test_evaluation_database_name_and_url_are_configurable() -> None:
    settings = Settings.from_environ({**_settings_env(), "ISSUESENSE_EVAL_DB_NAME": "other_eval"})
    assert make_url(settings.evaluation_database_url).database == "other_eval"
    explicit = "postgresql+pg8000://u:p@localhost/explicit_eval"
    settings = Settings.from_environ({**_settings_env(), "ISSUESENSE_EVAL_DATABASE_URL": explicit})
    assert settings.evaluation_database_url == explicit


def test_allowlist_accepts_only_configured_repository() -> None:
    settings = Settings.from_environ(_settings_env())
    assert settings.repository_is_allowed("astral-sh/uv")
    assert not settings.repository_is_allowed("other/project")
    with pytest.raises(ConfigurationError):
        Settings.from_environ(
            {**_settings_env(), "ISSUESENSE_ALLOWED_REPOSITORIES": "https://github.com/a/b"}
        )


def test_password_is_required_unless_direct_urls_are_supplied() -> None:
    values = _settings_env()
    values.pop("ISSUESENSE_DB_PASSWORD")
    with pytest.raises(ConfigurationError):
        Settings.from_environ(values)
    direct = {
        "ISSUESENSE_DATABASE_URL": "postgresql+pg8000://u:p@localhost/issuesense",
        "ISSUESENSE_TEST_DATABASE_URL": "postgresql+pg8000://u:p@localhost/issuesense_test",
    }
    settings = Settings.from_environ(direct)
    assert settings.database_url.startswith("postgresql+pg8000://")


def test_parse_dotenv_and_bad_allowlist() -> None:
    with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix=".pytest-dotenv-") as directory:
        path = Path(directory) / ".env"
        path.write_text("# comment\nA=value\nB='quoted value'\n", encoding="utf-8")
        assert parse_dotenv(path) == {"A": "value", "B": "quoted value"}
    assert parse_repository_slug("astral-sh/uv") == ("astral-sh", "uv")
    with pytest.raises(ConfigurationError):
        parse_repository_slug("https://github.com/astral-sh/uv")


def test_test_database_guard_rejects_development_database() -> None:
    require_test_database("postgresql+pg8000://u:p@localhost:55432/issuesense_test")
    require_test_database("postgresql+pg8000://u:p@localhost:55432/issuesense_r3_test")
    for name in (
        "issuesense",
        "issuesense_eval",
        "issuesense_r3",
        "other_test",
        "issuesense_test_2",
    ):
        with pytest.raises(ConfigurationError):
            require_test_database(f"postgresql+pg8000://u:p@127.0.0.1:55432/{name}")


def test_test_suite_subprocess_refuses_development_database(
    test_settings: Settings,
) -> None:
    development_url = make_url(test_settings.test_database_url).set(database="issuesense")
    environment = {
        **os.environ,
        "ISSUESENSE_TEST_DATABASE_URL": development_url.render_as_string(hide_password=False),
    }
    project_root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_guard_probe.py",
        ],
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode != 0
    assert "target database must be issuesense_test" in (completed.stdout + completed.stderr)
