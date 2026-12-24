from issuesense.evaluation.long_error import (
    fenced_blocks,
    first_pattern_block,
    long_error_block,
)


def test_fenced_blocks_support_backticks_tildes_and_unclosed_fences() -> None:
    body = "intro\n```python\nprint(1)\n```\n~~~\nfoo\n~~~\n````\nlast\n"
    assert list(fenced_blocks(body)) == ["print(1)\n", "foo\n", "last\n"]


def test_first_matching_error_block_skips_non_error_blocks() -> None:
    body = "```\nno error here\n```\n```\nValueError: long input\n```\n"
    assert first_pattern_block(body) == "ValueError: long input"
    assert long_error_block(body) is None
    assert long_error_block("```\n" + "x" * 260 + "\n```\n") is None


def test_long_error_uses_first_matching_block_and_does_not_fall_through() -> None:
    body = (
        "```\nerror: tiny\n```\n```\nTraceback (most recent call last):\n" + "x" * 300 + "\n```\n"
    )
    assert first_pattern_block(body) is not None
    assert long_error_block(body) is None
    long_body = "```\nTraceback (most recent call last):\n" + "x" * 300 + "\n```\n"
    block = long_error_block(long_body)
    assert block is not None
    assert len(block) > 256
    cleaned = long_error_block("```\nerror: #123 " + "y" * 300 + "\n```\n")
    assert cleaned is not None
    assert "#123" not in cleaned
