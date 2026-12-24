from pathlib import Path

from issuesense.evaluation.final_setting import load_final_setting


def test_r2a1_final_setting_selects_b2_at_index_60() -> None:
    index, setting = load_final_setting()
    assert index == 60
    assert setting.tokenizer == "B2"
    assert setting.config_hash == "543ce79cca2aada6b5f53a4085f9bd1f2ab575cc4b2ee6b41ee36f1319907fda"


def test_old_r2a_final_setting_remains_loadable() -> None:
    index, setting = load_final_setting(Path("eval/final-setting-r2a.json"), ("A", "B"))
    assert index == 60
    assert setting.tokenizer == "B"
