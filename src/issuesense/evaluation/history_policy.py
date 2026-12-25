"""Strict policy for supported (unrecorded) historical text differences."""

from __future__ import annotations

import re
from collections.abc import Mapping

# The exact test agreed on 2026-12-25.  Literal text is compared byte for byte;
# no whitespace is normalized.  Code spans stay literal, therefore a reference
# or checkbox inside code is never cut.
_BOX = r"(?m:^)(?P<pre>[ \t>]*(?:[-*+]|\d+[.)])[ \t]+)\[(?P<box>[ xX])\](?=[ \t])"
_URL = (
    r"https://github\.com/(?P<u>[\w.-]+/[\w.-]+)/(?P<kind>issues|pull)/"
    r"(?P<un>\d+)(?P<frag>#[\w-]+)?(?![\w/])"
)
_SHORT = r"(?<![\w/&#.-])(?P<s>[\w.-]+/[\w.-]+)?\#(?P<sn>\d+)(?!\w)"
_TOKEN = re.compile(f"{_BOX}|{_URL}|{_SHORT}")
_CODE = re.compile(
    r"(?ms)^[ \t>]*(?P<f>```+|~~~+).*?(?:^[ \t>]*(?P=f)[`~]*[ \t]*\r?$|\Z)"
    r"|(?P<q>`+)(?!`).+?(?<!`)(?P=q)(?!`)"
)


def split_places(text: str) -> tuple[list[str], list[tuple[str, str, int, str]]]:
    """Cut text at checkboxes and issue references outside code.

    Returns ``(literal_parts, places)``.  A place is
    ``(kind, repository-or-empty, number-or-zero, anchor)``.  Checkbox places
    use kind ``box`` and the mark (space or x) in the second element.
    """

    code = [match.span() for match in _CODE.finditer(text)]
    literals: list[str] = []
    places: list[tuple[str, str, int, str]] = []
    at = 0
    for match in _TOKEN.finditer(text):
        if any(start <= match.start() < end for start, end in code):
            continue
        if match["box"] is not None:
            literals.append(text[at : match.end("pre")])
            places.append(("box", match["box"].lower(), 0, ""))
        elif match["u"]:
            literals.append(text[at : match.start()])
            places.append(("url", match["u"].lower(), int(match["un"]), match["frag"] or ""))
        else:
            literals.append(text[at : match.start()])
            places.append(("short", (match["s"] or "").lower(), int(match["sn"]), ""))
        at = match.end()
    return [*literals, text[at:]], places


def classify_unrecorded_change(
    stored: str,
    current: str,
    repository: str,
    confirmations: Mapping[str, str],
) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Return the discrepancy category and old->new moved addresses.

    ``unexplained`` is returned for anything else.  Every moved address must
    be confirmed by the recorded answer: old canonical repository#number to
    new canonical repository#number.
    """

    (literal_stored, places_stored), (literal_current, places_current) = (
        split_places(stored),
        split_places(current),
    )
    if literal_stored != literal_current or len(places_stored) != len(places_current):
        return "unexplained", ()
    boxes = False
    same_name = False
    moved: list[tuple[str, str]] = []
    for old_place, new_place in zip(places_stored, places_current, strict=True):
        if old_place == new_place:
            continue
        if old_place[0] != new_place[0]:
            return "unexplained", ()
        if old_place[0] == "box":
            boxes = True
            continue
        # GitHub writes the full form when it rewrites a reference.
        if old_place[0] == "short" and not new_place[1]:
            return "unexplained", ()
        old = (old_place[1] or repository.lower(), old_place[2])
        new = (new_place[1], new_place[2])
        if old == new and old_place[3] == new_place[3]:
            same_name = True
        elif new_place[3] in ("", old_place[3]):
            moved.append((f"{old[0]}#{old[1]}", f"{new[0]}#{new[1]}"))
        else:
            return "unexplained", ()
    for old_address, new_address in moved:
        if confirmations.get(old_address) != new_address:
            return "unexplained", tuple(moved)
    kinds = [
        name
        for name, present in (
            ("checkbox", boxes),
            ("full name of the same issue", same_name),
            ("moved issue", bool(moved)),
        )
        if present
    ]
    return (" + ".join(kinds) if kinds else "unexplained"), tuple(moved)
