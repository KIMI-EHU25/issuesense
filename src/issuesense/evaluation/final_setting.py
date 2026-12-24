"""Read the frozen setting selected on both repositories after the protocol run."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from issuesense.errors import IssueSenseError
from issuesense.evaluation.bm25 import BM25Setting, all_settings

FINAL_SETTING_PATH = Path("eval/final-setting-r2a1.json")


def load_final_setting(
    path: Path = FINAL_SETTING_PATH,
    tokenizers: Sequence[str] = ("A", "B2"),
) -> tuple[int, BM25Setting]:
    try:
        payload = json.loads(path.read_text())
        setting_index = int(payload["setting_index"])
        expected_hash = str(payload["config_hash"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise IssueSenseError("The frozen final setting file is missing or invalid") from exc
    settings = all_settings(tokenizers)
    if not 0 <= setting_index < len(settings):
        raise IssueSenseError("The frozen final setting index is invalid")
    setting = settings[setting_index]
    if setting.config_hash != expected_hash:
        raise IssueSenseError("The frozen final setting hash does not match the setting list")
    return setting_index, setting
