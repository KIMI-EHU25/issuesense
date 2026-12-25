import re

import pytest
import Stemmer  # type: ignore[import-not-found]

from issuesense.evaluation.tokenizer import (
    TOKENIZER_VERSIONS,
    Tokenizer,
    b2_parts,
    tokenizer,
)

_R0_STEMMER = Stemmer.Stemmer("english")
_R0_ISSUE_REF = re.compile(r"(?:https?://github\.com/\S+/(?:issues|pull)/\d+\S*)|#\d+")


def _r0_toks(s: str, split_ident: bool = False) -> list[str]:
    """The initial baseline pilot tokenizer, kept here only as a test oracle for version A."""

    s = re.sub(r"<!--.*?-->", " ", s or "", flags=re.S)
    s = _R0_ISSUE_REF.sub(" ", s)
    out = []
    for w in re.findall(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*", s):
        w = w.strip(".-")
        lowered = w.lower()
        if not lowered:
            continue
        out.append(_R0_STEMMER.stemWord(lowered))
        if split_ident:
            parts = [p.lower() for p in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", w)]
            if len(parts) > 1:
                out += [_R0_STEMMER.stemWord(p) for p in parts]
    return out


@pytest.mark.parametrize(
    "text",
    [
        "ValueError in src/issuesense/ingest.py: get_issue_by_number",
        "no-cache-dir --maxfail E501 3.12.3 v1.2.3",
        "HTTPError XMLHttpRequest <b>does-not-exist</b>",
        "see #123 and https://github.com/owner/repo/issues/45 <!-- hidden words -->",
        'Traceback (most recent call last):\n  File "app.py", line 42\nValueError: bad',
    ],
)
def test_tokenizer_a_is_exactly_the_r0_tokenizer(text: str) -> None:
    assert tokenizer("A").tokenize(text) == _r0_toks(text, split_ident=False)


@pytest.mark.parametrize("version", TOKENIZER_VERSIONS)
def test_both_tokenizers_remove_comments_references_and_links(version: str) -> None:
    tokens = tokenizer(version).tokenize(
        "alpha <!-- hidden-error --> beta #123 "
        "https://github.com/owner/repo/issues/45 "
        "https://github.com/owner/repo/pull/46#issuecomment "
        "exit code 2 and 3.12"
    )
    assert "hidden" not in tokens
    assert "error" not in tokens
    assert "123" not in tokens
    assert "45" not in tokens
    assert "46" not in tokens
    assert tokens == ["alpha", "beta", "exit", "code", "2", "and", "3.12"]


def test_b_exception_names_keep_the_whole_identifier_and_add_parts() -> None:
    assert tokenizer("B").tokenize("ValueError ModuleNotFoundError") == [
        "valueerror",
        "valu",
        "error",
        "modulenotfounderror",
        "modul",
        "not",
        "found",
        "error",
    ]


def test_b_file_paths_and_dotted_names() -> None:
    tokens = tokenizer("B").tokenize("src/issuesense/ingest.py importlib.metadata.version")
    assert "ingest.pi" in tokens
    assert {"ingest", "py"} <= set(tokens)
    assert "importlib.metadata.vers" in tokens
    assert {"importlib", "metadata", "version"} <= set(tokens)


def test_b_function_names_and_case_changes() -> None:
    tokens = tokenizer("B").tokenize("get_issue_by_number parseResponse")
    assert "get_issue_by_numb" in tokens
    assert {"get", "issu", "by", "number"} <= set(tokens)
    assert "parserespons" in tokens
    assert {"pars", "respons"} <= set(tokens)


def test_b_cli_flags_error_codes_and_hyphenated_names() -> None:
    tokens = tokenizer("B").tokenize("--no-cache-dir --ignore-missing-imports E501 Content-Length")
    assert "no-cache-dir" in tokens
    assert {"no", "cach", "dir"} <= set(tokens)
    assert "ignore-missing-import" in tokens
    assert {"ignor", "miss", "import"} <= set(tokens)
    assert "e501" in tokens
    assert {"e", "501"} <= set(tokens)
    assert "content-length" in tokens
    assert {"content", "length"} <= set(tokens)


def test_b_never_splits_version_numbers() -> None:
    text = "3.12.3 3.12.0rc1 v1.2.3"
    assert tokenizer("B").tokenize(text) == ["3.12.3", "3.12.0rc1", "v1.2.3"]
    assert tokenizer("A").tokenize(text) == ["3.12.3", "3.12.0rc1", "v1.2.3"]


def test_b_abbreviations_are_split_at_case_boundaries() -> None:
    tokens = tokenizer("B").tokenize("HTTPError XMLHttpRequest JSON CLI HTTPSConnection")
    assert tokenizer("B").tokenize("JSON CLI") == ["json", "cli"]
    assert {"http", "error"} <= set(tokens)
    assert {"xml", "request"} <= set(tokens)
    assert {"https", "connect"} <= set(tokens)


def test_b_stack_trace_cleaning() -> None:
    text = (
        "Traceback (most recent call last):\n"
        '  File "/home/user/app/utils.py", line 42, in run\n'
        '    raise ValueError("bad https://github.com/a/b/pull/9")\n'
        "ValueError: invalid <!-- private note --> #123\n"
    )
    tokens = tokenizer("B").tokenize(text)
    for expected in ("traceback", "utils.pi", "util", "py", "line", "42", "valueerror", "valu"):
        assert expected in tokens
    assert "private" not in tokens
    assert "9" not in tokens
    assert "123" not in tokens


def test_unknown_tokenizer_version_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown tokenizer version"):
        Tokenizer("C")


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("E501", []),
        ("F401", []),
        ("py312", []),
        ("utf8Decoder", []),
        ("PEP508Error", []),
        ("x86_64", ["x86", "64"]),
        ("HTTPError", ["HTTP", "Error"]),
        ("parseResponse", ["parse", "Response"]),
        ("get_issue_by_number", ["get", "issue", "by", "number"]),
        ("no-cache-dir", ["no", "cache", "dir"]),
        ("ruff-0.1.2", ["ruff", "0", "1", "2"]),
        ("3.12.3", []),
        ("3.12.0rc1", []),
        ("v1.2.3", []),
        ("v2.9.0.post0", []),
        ("3.11.7_1", []),
        ("1.84.1-x86_64-unknown-linux-gnu", []),
    ],
)
def test_b2_parts_are_exactly_the_corrected_rule(word: str, expected: list[str]) -> None:
    assert b2_parts(word) == expected


def test_b2_keeps_the_whole_word_and_adds_only_the_corrected_parts() -> None:
    tokens = tokenizer("B2").tokenize("E501 F401 py312 x86_64 HTTPError parseResponse")
    assert "e501" in tokens
    assert "f401" in tokens
    assert "py312" in tokens
    assert "x86" in tokens and "64" in tokens
    assert {"httperror", "http", "error"} <= set(tokens)
    assert {"parserespons", "pars", "respons"} <= set(tokens)
    assert "501" not in tokens
    assert "401" not in tokens
