"""Steps 0 to 3 of ``r6-run.md`` in order: database, acquisition, moved
references, dataset, separate dataset check. No rank and no hit.

``start`` begins once. Every step must end with exit code 0, otherwise nothing
after it runs. The acquisition is never repeated here: after a network pause
this program ends with code 75, and a person starts ``resume``, which the
acquisition tool permits only for the recorded run and position. Only the
question for moved references is asked again, and only after its own exit code
for a network interruption, because each answer is kept.

The log holds times, step names, attempts and exit codes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from r6_acquire import NETWORK_PAUSE, Record

from issuesense.errors import IssueSenseError
from issuesense.safe_output import describe_failure, run_safely

EVAL = Path(__file__).resolve().parent
REFERENCE_ATTEMPTS = 200
STEPS = ("database", "acquisition", "references", "dataset", "check")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(command: Sequence[str]) -> int:
    return subprocess.run(command, check=False).returncode


def run_phase(
    mode: str,
    commands: Mapping[str, Sequence[str]],
    record: Path,
    log: Path,
    *,
    execute: Callable[[Sequence[str]], int] = execute,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    def note(step: str, code: int | str, attempt: int = 1) -> None:
        entry = {"at": datetime.now(UTC).isoformat(), "mode": mode, "step": step}
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as handle:
            handle.write(json.dumps({**entry, "attempt": attempt, "exit": code}) + "\n")
        print(f"[{entry['at'][11:19]}Z] {step}: attempt {attempt}, exit {code}", flush=True)

    def last_event() -> str:
        try:
            return str(Record.load(record).events[-1]["event"])
        except IssueSenseError as exc:
            return describe_failure(exc)

    for step in STEPS:
        if step == "database" and mode == "resume":
            continue
        attempts = REFERENCE_ATTEMPTS if step == "references" else 1
        for attempt in range(1, attempts + 1):
            code = execute(commands[step])
            note(step, code, attempt)
            if code != NETWORK_PAUSE or attempt == attempts:
                break
            sleep(10)
        if step == "acquisition" and code in (0, NETWORK_PAUSE):
            # The exit code alone is no proof; the record must say the same.
            wanted = "finished" if code == 0 else "network_pause"
            if (found := last_event()) != wanted:
                note(step, f"record says: {found}")
                code = 1
        if code == NETWORK_PAUSE and step in ("acquisition", "references"):
            print(f"PAUSED by the network in step {step}; nothing after it was started")
            return NETWORK_PAUSE
        if code != 0:
            print(f"STOPPED in step {step}; nothing after it was started")
            return 1
    print("steps 0 to 3 are complete, the dataset check has passed")
    return 0


def build_commands(args: argparse.Namespace) -> dict[str, list[str]]:
    def tool(name: str, *more: str) -> list[str]:
        return [sys.executable, str(EVAL / name), *more]

    common = [
        "--repositories",
        *args.repositories,
        "--protocol-freeze",
        str(args.protocol_freeze),
    ]
    dataset = str(args.output_dir / "dataset.json")
    references = str(args.output_dir / "reference-confirmations.json")
    record = str(args.output_dir / "acquisition.json")
    acquisition = [args.mode, *common, "--record", record, "--dataset", dataset]
    return {
        "database": tool("r6_db.py", "init"),
        "acquisition": tool("r6_acquire.py", *acquisition),
        "references": tool("r6_reference_check.py", *common, "--output", references),
        "dataset": tool(
            "r6_dataset.py",
            *common,
            "--name",
            args.name,
            "--output",
            dataset,
            "--reference-confirmations",
            references,
        ),
        "check": [*shlex.split(args.check), dataset],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("start", "resume"))
    parser.add_argument("--repositories", nargs="+", required=True)
    parser.add_argument("--protocol-freeze", type=Path, required=True)
    parser.add_argument("--deviation", type=Path, required=True, help="signed deviation record")
    parser.add_argument("--check", required=True, help="command; the dataset path is added")
    parser.add_argument("--name", default="r6-final")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/r6"))
    args = parser.parse_args(argv)
    try:
        freeze = json.loads(args.protocol_freeze.read_text())
        deviation = json.loads(args.deviation.read_text())
    except (OSError, ValueError):
        raise SystemExit("STOPPED: a signed record is missing or unreadable") from None
    if freeze.get("launcher_sha256") != file_sha256(Path(__file__)):
        raise SystemExit("STOPPED: this program is not the one of the protocol freeze")
    if deviation.get("replacement_freeze_sha256") != file_sha256(args.protocol_freeze):
        raise SystemExit("STOPPED: the deviation record does not name this protocol freeze")
    output = args.output_dir
    return run_phase(
        args.mode, build_commands(args), output / "acquisition.json", output / "phase1.jsonl"
    )


if __name__ == "__main__":
    raise SystemExit(run_safely(main))
