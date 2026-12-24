import pytest

from issuesense import cli
from issuesense.errors import IngestPausedError


def test_paused_ingest_exits_nonzero_and_asks_for_rerun(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def paused(*args: object, **kwargs: object) -> int:
        raise IngestPausedError(
            "GitHub is unavailable after retries; run the same ingest command again to resume."
        )

    monkeypatch.setattr(cli, "_run_ingest", paused)
    code = cli.main(["ingest", "astral-sh/uv"])
    captured = capsys.readouterr()
    assert code == 1
    assert "run the same ingest command again" in captured.err


@pytest.mark.parametrize("raw", ["0", "101", "-1", "abc"])
def test_search_limit_accepts_only_1_to_100(raw: str, capsys: pytest.CaptureFixture[str]) -> None:
    parser = cli.build_parser()
    with pytest.raises(SystemExit) as caught:
        parser.parse_args(["search", "owner/repo", "--limit", raw])
    assert caught.value.code == 2
    assert "limit must be an integer from 1 to 100" in capsys.readouterr().err


def test_search_limit_accepts_the_boundaries() -> None:
    parser = cli.build_parser()
    assert parser.parse_args(["search", "owner/repo", "--limit", "1"]).limit == 1
    assert parser.parse_args(["search", "owner/repo", "--limit", "100"]).limit == 100
