"""The launcher stops at the first failure; exit codes come from real processes."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import r6_phase1  # type: ignore[import-not-found]  # noqa: E402
from r6_acquire import SCHEMA  # type: ignore[import-not-found]  # noqa: E402

PAUSE = 75


class Stage:
    """Each step is a small program: it notes its name and ends as planned."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.record = folder / "acquisition.json"
        self.log = folder / "phase1.jsonl"
        self.calls = folder / "calls"
        self.codes: dict[str, list[int]] = {}
        self.last_event: str | None = "finished"
        self.slept: list[float] = []

    def run(self, mode: str = "start") -> int:
        self.calls.write_text("")
        commands = {}
        for step in r6_phase1.STEPS:
            plan = self.folder / f"{step}.plan"
            plan.write_text(json.dumps(self.codes.get(step, [0])))
            event = self.last_event if step == "acquisition" else None
            payload = {"schema": SCHEMA, "identity": {}, "events": [{"event": event}]}
            code = (
                "import json, os, pathlib, signal, sys\n"
                f"open({str(self.calls)!r}, 'a').write({step!r} + '\\n')\n"
                f"plan = pathlib.Path({str(plan)!r}); codes = json.loads(plan.read_text())\n"
                "plan.write_text(json.dumps(codes[1:] or codes))\n"
                f"record = pathlib.Path({str(self.record)!r})\n"
                f"if {event!r}: record.write_text({json.dumps(payload)!r})\n"
                "if codes[0] < 0: os.kill(os.getpid(), -codes[0])\n"
                "sys.exit(codes[0])\n"
            )
            commands[step] = [sys.executable, "-I", "-c", code]
        return int(
            r6_phase1.run_phase(mode, commands, self.record, self.log, sleep=self.slept.append)
        )

    @property
    def called(self) -> list[str]:
        return self.calls.read_text().split()


@pytest.fixture
def stage(tmp_path: Path) -> Stage:
    return Stage(tmp_path)


def test_all_steps_run_once_and_in_order(stage: Stage) -> None:
    assert stage.run() == 0
    assert stage.called == ["database", "acquisition", "references", "dataset", "check"]
    entries = [json.loads(line) for line in stage.log.read_text().splitlines()]
    assert [entry["exit"] for entry in entries] == [0] * 5
    assert set(entries[0]) == {"at", "mode", "step", "attempt", "exit"}


def test_a_network_pause_ends_the_launcher_and_resume_skips_only_the_database(
    stage: Stage,
) -> None:
    stage.codes["acquisition"], stage.last_event = [PAUSE], "network_pause"
    assert stage.run() == PAUSE
    assert stage.called == ["database", "acquisition"]  # one attempt, no loop
    stage.codes["acquisition"], stage.last_event = [0], "finished"
    assert stage.run("resume") == 0
    assert stage.called == ["acquisition", "references", "dataset", "check"]


@pytest.mark.parametrize("code", [1, 2, 130, -9, -15])
@pytest.mark.parametrize("step", r6_phase1.STEPS)
def test_every_other_exit_code_stops_before_the_next_step(
    stage: Stage, step: str, code: int
) -> None:
    stage.codes[step] = [code]
    assert stage.run() == 1
    assert stage.called == list(r6_phase1.STEPS[: r6_phase1.STEPS.index(step) + 1])


@pytest.mark.parametrize("step", ["database", "dataset", "check"])
def test_the_pause_code_means_nothing_in_a_step_without_a_pause(stage: Stage, step: str) -> None:
    stage.codes[step] = [PAUSE]
    assert stage.run() == 1
    assert stage.called[-1] == step


@pytest.mark.parametrize(
    ("code", "event"),
    [
        (PAUSE, "start"),
        (PAUSE, "stopped"),
        (PAUSE, "finished"),
        (PAUSE, None),
        (0, "network_pause"),
        (0, None),
    ],
)
def test_an_exit_code_without_the_same_record_is_a_failure(
    stage: Stage, code: int, event: str | None
) -> None:
    stage.codes["acquisition"], stage.last_event = [code], event
    assert stage.run() == 1
    assert stage.called == ["database", "acquisition"]


def test_only_a_network_interruption_repeats_the_reference_question(stage: Stage) -> None:
    stage.codes["references"] = [PAUSE, PAUSE, 0]
    assert stage.run() == 0
    assert stage.called.count("references") == 3 and len(stage.slept) == 2
    stage.codes["references"] = [PAUSE, 2, 0]
    assert stage.run() == 1
    assert stage.called.count("references") == 2 and "dataset" not in stage.called


def test_a_long_interruption_of_the_reference_question_is_a_pause(
    stage: Stage, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(r6_phase1, "REFERENCE_ATTEMPTS", 3)
    stage.codes["references"] = [PAUSE]
    assert stage.run() == PAUSE
    assert stage.called.count("references") == 3 and "dataset" not in stage.called


def _signed(folder: Path, **changes: str) -> list[str]:
    launcher = hashlib.sha256((ROOT / "eval" / "r6_phase1.py").read_bytes()).hexdigest()
    freeze, deviation = folder / "freeze.json", folder / "deviation.json"
    freeze.write_text(json.dumps({"launcher_sha256": changes.get("launcher", launcher)}))
    digest = hashlib.sha256(freeze.read_bytes()).hexdigest()
    deviation.write_text(json.dumps({"replacement_freeze_sha256": changes.get("freeze", digest)}))
    names = ["start", "--repositories", "a/b", "c/d", "--protocol-freeze", str(freeze)]
    more = ["--deviation", str(deviation), "--check", "python3 my_check.py db"]
    return [*names, *more, "--output-dir", str(folder / "out")]


def test_main_needs_the_signed_launcher_and_the_signed_deviation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, list[str]]] = []

    def run_phase(mode: str, commands: dict[str, list[str]], *paths: Path) -> int:
        seen.append(commands)
        return 0

    monkeypatch.setattr(r6_phase1, "run_phase", run_phase)
    with pytest.raises(SystemExit, match="not the one of the protocol freeze"):
        r6_phase1.main(_signed(tmp_path, launcher="0" * 64))
    with pytest.raises(SystemExit, match="does not name this protocol freeze"):
        r6_phase1.main(_signed(tmp_path, freeze="0" * 64))
    arguments = _signed(tmp_path)
    (tmp_path / "deviation.json").unlink()
    with pytest.raises(SystemExit, match="missing or unreadable"):
        r6_phase1.main(arguments)
    assert seen == []
    assert r6_phase1.main(_signed(tmp_path)) == 0
    dataset = str(tmp_path / "out" / "dataset.json")
    assert seen[0]["check"] == ["python3", "my_check.py", "db", dataset]
    assert seen[0]["acquisition"][2:7] == [
        "start",
        "--repositories",
        "a/b",
        "c/d",
        "--protocol-freeze",
    ]
    assert all(dataset in seen[0][step] for step in ("acquisition", "dataset"))
