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
