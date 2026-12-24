"""Plain, conservative rules for resolution evidence.

No model and no network.  The rules only describe what a stored source says.
When a pattern is unsure it returns nothing.  A missed statement is preferred
to a wrong one.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta

from issuesense.contracts import MAX_EXCERPT_CHARACTERS, AuthorRole, CommentKind

RULES_VERSION = "1.2"

# The audit policy agreed before the 1.2 audit: a comment kind that fails the
# 90% precision gate, or would show a wrong "fixed" statement, is switched off
# for the Beta.  Switched-off comments are still shown as unclassified source
# links but contribute no resolution label.  All four kinds are off: a check of
# every "declined" comment in uv found 43 correct, 32 wrong and 8 unclear.
DISABLED_COMMENT_KINDS: frozenset[CommentKind] = frozenset(
    {
        CommentKind.FIX_REFERENCE,
        CommentKind.WORKAROUND,
        CommentKind.EXPLANATION,
        CommentKind.DECLINED,
    }
)

_DECLINED_CLOSE_WINDOW = timedelta(days=30)

TEAM_ROLES = frozenset({AuthorRole.OWNER, AuthorRole.MEMBER, AuthorRole.COLLABORATOR})

_ASSOCIATION_ROLES = {
    "OWNER": AuthorRole.OWNER,
    "MEMBER": AuthorRole.MEMBER,
    "COLLABORATOR": AuthorRole.COLLABORATOR,
    "CONTRIBUTOR": AuthorRole.CONTRIBUTOR,
    "FIRST_TIMER": AuthorRole.OTHER,
    "FIRST_TIME_CONTRIBUTOR": AuthorRole.OTHER,
    "MANNEQUIN": AuthorRole.OTHER,
    "NONE": AuthorRole.OTHER,
}

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_SENTENCE_BOUNDARY = re.compile(r"[.!?]+(?=\s|$)|\n+")
_LIST_ITEM_MARKER = re.compile(r"(?m)^[ \t]*\d+\.(?=[ \t]|$)")
_EMAIL_CUT = re.compile(
    r"(?:on\s+.{1,250}?wrote:\s*|—?\s*reply to this email directly|"
    r"you are receiving this because|message id:)",
    re.IGNORECASE,
)

_GITHUB_PULL_URL = re.compile(
    r"https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/pull/(\d+)\b",
    re.IGNORECASE,
)
_SHORT_SLUG_REF = re.compile(r"(?<![\w./-])([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)#(\d+)\b")
_SHORT_NUMBER_REF = re.compile(r"(?<![\w/#])#(\d+)\b")


def author_role_from(association: str, author_kind: str) -> AuthorRole:
    """Map GitHub's listed association and author kind to contract vocabulary."""

    if author_kind == "bot":
        return AuthorRole.BOT
    if author_kind == "deleted":
        return AuthorRole.UNKNOWN
    return _ASSOCIATION_ROLES.get(association.upper(), AuthorRole.OTHER)


def is_team_role(role: AuthorRole) -> bool:
    return role in TEAM_ROLES


def clean_comment_text(body: str) -> str:
    """Remove quoted lines, fenced code blocks and HTML comments.

    Control and invisible characters are removed as well, so hostile text
    cannot break matching or an excerpt.  Ordinary words are never rewritten.
    """

    text = _HTML_COMMENT.sub(
        " ",
        body.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\u2019", "'")
        .replace("\u2018", "'"),
    )
    email_cut = _EMAIL_CUT.search(text)
    if email_cut is not None:
        text = text[: email_cut.start()]
    kept: list[str] = []
    fence: str | None = None
    for line in text.split("\n"):
        stripped = line.lstrip()
        if fence is not None:
            if stripped.startswith(fence):
                fence = None
            continue
        if stripped.startswith("```") or stripped.startswith("~~~"):
            fence = stripped[:3]
            kept.append("[code block]")
            continue
        if stripped.startswith(">"):
            continue
        kept.append(line)
    return _remove_invisible("\n".join(kept))


def sanitize_comment_body(body: str) -> str:
    """Make comment text storable in PostgreSQL without changing its meaning.

    PostgreSQL text cannot contain a NUL byte or an unpaired surrogate.  Those
    characters are removed from the stored body; display excerpts always go
    through the stricter invisible-character removal and never reach logs.
    """

    return "".join(
        character
        for character in body
        if character != "\x00" and not 0xD800 <= ord(character) <= 0xDFFF
    )


def _remove_invisible(text: str) -> str:
    characters: list[str] = []
    for character in text:
        if character == "\n":
            characters.append(character)
        elif character == "\t" or character.isspace():
            characters.append(" ")
        elif unicodedata.category(character).startswith("C"):
            continue
        else:
            characters.append(character)
    return "".join(characters)


@dataclass(frozen=True)
class PullRequestReference:
    repository: str
    number: int

    @property
    def key(self) -> tuple[str, int]:
        return (self.repository.lower(), self.number)


def extract_pr_references(
    text: str, default_repository: str | None = None
) -> tuple[PullRequestReference, ...]:
    """Find explicit pull-request references in text.

    A bare ``#123`` is only a candidate: the caller still has to look it up
    and confirm that it is a pull request.  Issue links are not treated as a
    source of a fix claim.
    """

    references: list[PullRequestReference] = []
    covered: list[tuple[int, int]] = []

    def occupied(start: int, end: int) -> bool:
        return any(start < right and end > left for left, right in covered)

    for match in _GITHUB_PULL_URL.finditer(text):
        repository = f"{match.group(1)}/{match.group(2)}".lower()
        references.append(PullRequestReference(repository=repository, number=int(match.group(3))))
        covered.append(match.span())
    for match in _SHORT_SLUG_REF.finditer(text):
        if occupied(*match.span()):
            continue
        references.append(
            PullRequestReference(repository=match.group(1).lower(), number=int(match.group(2)))
        )
        covered.append(match.span())
    if default_repository is not None:
        for match in _SHORT_NUMBER_REF.finditer(text):
            if occupied(*match.span()):
                continue
            references.append(
                PullRequestReference(
                    repository=default_repository.lower(), number=int(match.group(1))
                )
            )
            covered.append(match.span())
    unique: dict[tuple[str, int], PullRequestReference] = {}
    for reference in references:
        unique.setdefault(reference.key, reference)
    return tuple(unique.values())


def _sentences(text: str) -> Iterator[tuple[int, int, str]]:
    start = 0
    for match in _sentence_boundaries(text):
        end = match.end()
        if end > start:
            yield start, end, text[start:end]
        start = end
    if start < len(text):
        yield start, len(text), text[start:]


def _sentence_span(text: str, start: int, end: int) -> tuple[int, int]:
    boundaries = _sentence_boundaries(text)
    left = 0
    for match in boundaries:
        if match.end() <= start:
            left = match.end()
        else:
            break
    right = len(text)
    for match in boundaries:
        if match.start() >= end:
            right = match.end()
            break
    return left, right


def _sentence_boundaries(text: str) -> list[re.Match[str]]:
    list_marker_dots = {match.end() - 1 for match in _LIST_ITEM_MARKER.finditer(text)}
    return [
        match
        for match in _SENTENCE_BOUNDARY.finditer(text)
        if not (match.start() in list_marker_dots and match.group(0).startswith("."))
    ]


def _window(text: str, start: int, end: int, limit: int) -> tuple[str, bool]:
    left, _ = _sentence_span(text, start, end)
    excerpt = _normalise_space(text[left:]).strip()
    if len(excerpt) <= limit:
        return excerpt, False
    return excerpt[:limit].rstrip(), True


def _normalise_space(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def excerpt_around(
    text: str,
    start: int,
    end: int,
    *,
    limit: int = MAX_EXCERPT_CHARACTERS,
) -> tuple[str, bool]:
    """Return the matched sentence and following text, up to ``limit`` chars."""

    if limit < 1:
        return "", True
    if not text:
        return "", False
    start = max(0, min(start, len(text)))
    end = max(start, min(end, len(text)))
    return _window(text, start, end, limit)


def excerpt_from_start(text: str, *, limit: int = MAX_EXCERPT_CHARACTERS) -> tuple[str, bool]:
    excerpt = _normalise_space(text).strip()
    if len(excerpt) <= limit:
        return excerpt, False
    return excerpt[:limit].rstrip(), True


_PR_REFERENCE_PATTERN = (
    r"(?:#\d+|https?://github\.com/[^\s)>]+/pull/\d+"
    r"|[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+#\d+)"
)
_FIX_VERB = r"(?:fixed|resolved|addressed|solved|handled|closed)"
_FIX_BY_REFERENCE = re.compile(
    rf"(?i)\b{_FIX_VERB}\s+(?:by|in|with|via|at)\s+"
    rf"(?:the\s+|this\s+|that\s+)?(?:pr\s*|pull request\s*)?{_PR_REFERENCE_PATTERN}"
)
_REFERENCE_FIXES = re.compile(
    rf"(?i)(?:{_PR_REFERENCE_PATTERN})\s+"
    r"(?:fix(?:es|ed)?|resolv(?:es|ed)?|address(?:es|ed)?|clos(?:es|ed)?|solv(?:es|ed)?)\b"
)
_PR_TO_FIX = re.compile(
    rf"(?i)\b(?:pr|pull request)\s*(?:{_PR_REFERENCE_PATTERN})?"
    rf"[^.\n]{{0,40}}\b(?:fix(?:es|ed)?|resolv(?:es|ed)?|address(?:es|ed)?|clos(?:es|ed)?|"
    rf"solv(?:es|ed)?)\b"
)
_FIX_LABEL = re.compile(rf"(?i)\bfix(?:ed)?\s*[:=-]\s*{_PR_REFERENCE_PATTERN}")
_NEGATED_FIX = re.compile(
    r"(?i)\b(?:not|never|isn'?t|wasn'?t|hasn'?t|haven'?t|won'?t|wouldn'?t|"
    r"doesn'?t|didn'?t|cannot|can'?t|no longer)\b[^.\n]{0,32}\b"
    r"(?:fixed|resolved|addressed|solved|handled|closed)\b"
)

_WORKAROUND_MATCH = re.compile(
    r"(?i)(?:"
    r"\b(?:a|an|the|my|our|current|neat|simple|quick|temporary|possible|potential|one|easy|"
    r"small|nice|known|decent)\s+workaround\b"
    r"|\bworkaround\s*(?::|=|-|\bis\b|\bwas\b|\bwould\b|\bthat\b|\bwhich\b|\bto\b|"
    r"\bcould\b|\bmay\b|\bmight\b)"
    r"|\bworkarounds?\s*:"
    r"|\b(?:as|for)\s+(?:a\s+)?workaround\b"
    r"|\bwork\s+around\b[^.\n]{0,60}\b(?:by|with|using|through|set|install|run|add|pass|use|try)\b"
    r"|\b(?:can|could|may|might|to)\s+work\s+around\b"
    r")"
)
_WORKAROUND_NEGATION = re.compile(
    r"(?i)\b(?:no(?!-)|not(?!-)|none|without|never|lacks?|lacking|doesn'?t|don'?t|didn'?t|"
    r"isn'?t|wasn'?t|can'?t|cannot|unable|fail(?:s|ed)?|does not|do not|did not|"
    r"is not|was not|didn'?t work|doesn'?t work|did not work|does not work)\b"
)

_WORKAROUND_ACTION = re.compile(
    r"(?is)\[code block\]|`[^`\n]+`|https?://|(?<![\w-])--?[A-Za-z][\w-]+|"
    r"\bUV_[A-Za-z0-9_]+|\b[A-Za-z0-9_.-]+\.(?:toml|py|sh|txt|ya?ml|json|cfg|ini)\b|"
    r"\[[A-Za-z0-9_.-]+\]|\b\w+\s*(?:==|>=|<=|~=)\s*\S|"
    r"\b(?:uv|pip|pipx|curl|wget|sed|export|source|ln|rm|cp|mv|brew|apt|apk|docker|"
    r"powershell|ssh-add|eval|direnv|pyenv)\b|\.venv\b|extra[ -]index\b"
)
_WORKAROUND_NOT_OFFER = re.compile(
    r"(?is)\b(?:have\s+to|has\s+to|had\s+to|need(?:s|ed)?\s+to|must|"
    r"users?\s+(?:need|have)\s+to|could)\s+work\s+around\b|"
    r"\b(?:i|we)\s+(?:am|are|'m|'re)?\s*(?:fine|happy|ok|okay)\s+with\b[^.\n]*\bworkaround\b|"
    r"\b(?:i|we)\s+have\s+(?:a|my|our)\s+workaround\b|\bbreaks?\s+my\s+workaround\b|"
    r"\bbreaks?\s+(?:the|a)\s+workaround\b|\bsomeone\s+suggested\s+a\s+workaround\b|"
    r"\bthere\s+(?:already\s+)?is\s+a\s+workaround\s+in\s+place\b|"
    r"\b(?:if|any|some)\b[^\n]{0,30}\bworkaround\b[^\n]{0,40}"
    r"\b(?:appreciated|please|let us know|missed|happy)\b|"
    r"\bwould\s+be\s+(?:much\s+)?appreciated\b|"
    r"\b(?:i|we)\s+would\s+be\s+happy\s+with\b[^.\n]*\bworkaround\b"
)
_WORKAROUND_DENIAL = re.compile(
    r"(?is)\b(?:does\s+not|doesn'?t|did\s+not|didn'?t|won'?t|will\s+not)\s+"
    r"(?:quite\s+)?work\b|\bnot\s+working\b|\bno\s+luck\b|"
    r"\bbreaks?\s+my\s+workaround\b"
)

_EXPLANATION_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:this|that|it)\s+(?:is|'s|was|happens?|occurs?)\s+(?:because|due to)\b",
        r"\b(?:we|uv)\b[^.\n]{0,100}\b(?:can'?t|cannot|don'?t|doesn'?t|won'?t)\b"
        r"[^.\n]{0,80}\bbecause\b",
        r"\b(?:we|uv)\b[^.\n]{0,100}\bdue to\b",
        r"\b(?:this|that|it)\b[^.\n]{0,80}\bdue to\b",
        r"\b(?:expected|normal|intended|correct|ok|fine)\b[^.\n]{0,80}\bbecause\b",
        r"\bthe reason\b",
        r"\bthat'?s why\b",
        r"\bthis is why\b",
        r"\b(?:intentionally|by design|as intended|not a bug|"
        r"works? as (?:designed|intended))\b",
        r"\b(?:is|are|it'?s)\s+(?:expected|normal|intended)\b",
        r"\bnot something we plan\b",
        r"\b(?:works?|behaves?)\s+this way\b",
        r"\bthis is how\b.*\bworks?\b",
    )
)
_EXPLANATION_UNCERTAIN = re.compile(
    r"(?i)\b(?:i\s+don'?t\s+know(?:\s+if|\s+whether)?|i\s+do\s+not\s+know|"
    r"i'?m\s+not\s+sure|not\s+sure\s+(?:if|why|whether))\b"
)
_EXPLANATION_ADVICE = re.compile(
    r"(?i)\b(?:you\s+(?:will\s+)?need\s+to|you\s+should|"
    r"you\s+can\s+(?:use|add|create|try|just)|i'?d\s+(?:recommend|suggest)|"
    r"i\s+(?:recommend|suggest))\b"
)

_DECLINE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bwon'?t\b",
        r"\bwill not\b",
        r"\bnot going to\b",
        r"\b(?:don'?t|do not|doesn'?t|does not)\s+(?:plan|intend)\b",
        r"\bunlikely\s+(?:to|that)\b",
        r"\bnot planned\b",
        r"\bno plans?\b",
        r"\bout of scope\b",
        r"\bwe\s+(?:avoid|avoided|decline|declined)\b",
        r"\bwe\s+don'?t think we'?ll\b",
        r"\bdecline(?:d|s)?\b",
        r"\bclosing (?:this )?as\b",
        r"\bclosing\b[^.\n]{0,60}\b(?:due to|because|since|lack of|no response|"
        r"no follow[- ]?up)\b",
        r"\bnot to support\b",
        r"\bnot something we (?:plan|want)\b",
        r"\bunfortunately\b[^.\n]{0,60}\b(?:not|won'?t|can'?t|unable)\b",
    )
)

_PROBLEM_REMAINS_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bstill\s+(?:occurs?|happens?|reproduc(?:es?|ible)|fails?|failing|broken|"
        r"present|an issue|see(?:ing)?\s+(?:this|the same)|getting|hitting|experiencing)\b",
        r"\b(?:not|isn'?t|is not|hasn'?t|has not|wasn'?t|was not|didn'?t|did not|"
        r"haven'?t|have not)\s+(?:been\s+)?(?:fixed|resolved|addressed)\b",
        r"\b(?:doesn'?t|does not|didn'?t|did not|won'?t|will not)\s+fix\b",
        r"\bproblem\s+(?:remains?|persists?|still)\b",
        r"\b(?:still|same)\s+(?:problem|issue)\b",
        r"\b(?:still|can still)\s+(?:reproduce|reproduce it|see it|see this)\b",
        r"\bworkaround\b[^.\n]{0,20}\b(?:doesn'?t|does not|didn'?t|did not)\s+work\b",
        r"\b(?:not|isn'?t)\s+working\b",
    )
)

_UNCERTAIN_FIX = re.compile(
    r"(?i)\b(?:purportedly|supposedly|allegedly|reportedly|"
    r"claimed\s+to\s+be\s+(?:fixed|resolved|addressed)|"
    r"claimed\s+(?:fixed|resolved|addressed))\b"
)


@dataclass(frozen=True)
class CommentAssessment:
    kind: CommentKind
    excerpt: str
    excerpt_truncated: bool
    problem_remains: bool


def _match_fix_reference(
    text: str,
    default_repository: str,
    merged_pull_requests: Collection[tuple[str, int]],
) -> tuple[int, int] | None:
    if not merged_pull_requests:
        return None
    merged_keys = {(repository.lower(), number) for repository, number in merged_pull_requests}
    for start, end, sentence in _sentences(text):
        if "?" in sentence or _NEGATED_FIX.search(sentence) or _UNCERTAIN_FIX.search(sentence):
            continue
        for pattern in (_FIX_BY_REFERENCE, _REFERENCE_FIXES, _PR_TO_FIX, _FIX_LABEL):
            for match in pattern.finditer(sentence):
                references = extract_pr_references(match.group(0), default_repository)
                if any(reference.key in merged_keys for reference in references):
                    return start, end
    return None


def _match_workaround(text: str) -> tuple[int, int] | None:
    for start, end, sentence in _sentences(text):
        if "?" in sentence:
            continue
        for match in _WORKAROUND_MATCH.finditer(sentence):
            local_start = max(0, match.start() - 60)
            local_end = min(len(sentence), match.end() + 60)
            if _WORKAROUND_NEGATION.search(sentence[local_start:local_end]):
                continue
            if _WORKAROUND_DENIAL.search(text[start : start + 400]):
                continue
            if _WORKAROUND_NOT_OFFER.search(sentence):
                continue
            window = sentence
            if sentence.rstrip().endswith(":") or re.search(
                r"(?i)\bworkaround\s*(?:is|was|:)", sentence
            ):
                window = text[start : min(len(text), start + 400)]
            if _WORKAROUND_ACTION.search(window):
                return start, end
    return None


def _match_explanation(text: str) -> tuple[int, int] | None:
    for start, end, sentence in _sentences(text):
        if "?" in sentence:
            continue
        if _EXPLANATION_UNCERTAIN.search(sentence) or _EXPLANATION_ADVICE.search(sentence):
            continue
        if any(pattern.search(sentence) for pattern in _EXPLANATION_PATTERNS):
            return start, end
    return None


def _match_decline(text: str) -> tuple[int, int] | None:
    for start, end, sentence in _sentences(text):
        if "?" in sentence:
            continue
        if any(pattern.search(sentence) for pattern in _DECLINE_PATTERNS):
            return start, end
    return None


def _near_closing(comment_created_at: datetime | None, issue_closed_at: datetime | None) -> bool:
    if comment_created_at is None or issue_closed_at is None:
        return True
    return abs(comment_created_at - issue_closed_at) <= _DECLINED_CLOSE_WINDOW


def _match_problem_remains(text: str) -> tuple[int, int] | None:
    for start, end, sentence in _sentences(text):
        if "?" in sentence:
            continue
        if any(pattern.search(sentence) for pattern in _PROBLEM_REMAINS_PATTERNS):
            return start, end
    return None


def assess_comment(
    body: str,
    *,
    role: AuthorRole,
    issue_state: str,
    issue_state_reason: str | None,
    default_repository: str,
    merged_pull_requests: Collection[tuple[str, int]] = (),
    comment_created_at: datetime | None = None,
    issue_closed_at: datetime | None = None,
) -> CommentAssessment | None:
    """Classify one non-minimized comment from stored text.

    Bot comments return ``None``.  Ordinary-user suggestions can only be
    workarounds.  A fix reference additionally needs a stored, merged PR.
    """

    if role is AuthorRole.BOT:
        return None
    text = clean_comment_text(body)
    if not text.strip():
        return None
    remaining = _match_problem_remains(text)
    team = is_team_role(role)
    matched: tuple[int, int] | None = None
    if team:
        fix_span = _match_fix_reference(text, default_repository, merged_pull_requests)
        if fix_span is not None:
            matched = fix_span
            kind = CommentKind.FIX_REFERENCE
        elif issue_state == "CLOSED" and issue_state_reason == "NOT_PLANNED":
            decline_span = _match_decline(text)
            if decline_span is not None and _near_closing(comment_created_at, issue_closed_at):
                matched = decline_span
                kind = CommentKind.DECLINED
            else:
                workaround_span = _match_workaround(text)
                if workaround_span is not None:
                    matched = workaround_span
                    kind = CommentKind.WORKAROUND
                else:
                    explanation_span = _match_explanation(text)
                    if explanation_span is not None:
                        matched = explanation_span
                        kind = CommentKind.EXPLANATION
                    else:
                        kind = CommentKind.UNCLASSIFIED
        else:
            workaround_span = _match_workaround(text)
            if workaround_span is not None:
                matched = workaround_span
                kind = CommentKind.WORKAROUND
            else:
                explanation_span = _match_explanation(text)
                if explanation_span is not None:
                    matched = explanation_span
                    kind = CommentKind.EXPLANATION
                else:
                    kind = CommentKind.UNCLASSIFIED
    else:
        workaround_span = _match_workaround(text)
        if workaround_span is not None:
            matched = workaround_span
            kind = CommentKind.WORKAROUND
        else:
            kind = CommentKind.UNCLASSIFIED

    if matched is not None:
        excerpt, truncated = excerpt_around(text, matched[0], matched[1])
    elif remaining is not None:
        excerpt, truncated = excerpt_around(text, remaining[0], remaining[1])
    else:
        excerpt, truncated = excerpt_from_start(text)
    return CommentAssessment(
        kind=kind,
        excerpt=excerpt,
        excerpt_truncated=truncated,
        problem_remains=remaining is not None,
    )


def switched_comment_kind(kind: CommentKind) -> CommentKind:
    """Return the Beta-visible kind after applying the one switch-off setting."""

    return CommentKind.UNCLASSIFIED if kind in DISABLED_COMMENT_KINDS else kind


def is_problem_remains(body: str) -> bool:
    """Whether cleaned text contains a conservative 'still broken' statement."""

    return _match_problem_remains(clean_comment_text(body)) is not None


def latest_timestamp(timestamps: Collection[datetime]) -> datetime | None:
    return max(timestamps) if timestamps else None
