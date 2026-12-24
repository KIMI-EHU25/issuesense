# R2a long-error query selection rules

These rules were fixed after the main benchmark and before counting or scoring
any long-error query. They are a product check, not part of the 72-setting
result. No pattern, threshold, cap, candidate rule or setting is loosened after
seeing the count.

## Inputs and cleaning

- Consider every dev-v1 eligible query: 212 for uv and 227 for ruff.
- Read the original body as the `issue_text_version` creation version for
  `field='body'` at the issue's `created_at`. If it is absent or a gap, the
  query has no fenced block and does not qualify.
- Clean the block before both pattern detection and length measurement with
  the same cleaning as tokenizer A/B: replace HTML comments (`<!--...-->`,
  dotall) with a space, then remove GitHub issue/PR URLs and `#<digits>`
  references. Trim leading/trailing whitespace. Do not lowercase the text.

## Fenced code blocks

- A block starts on a line with optional up to three spaces followed by a
  fence of at least three backticks or at least three tildes and an optional
  info string. It ends at the next line with optional up to three spaces and
  at least the same number of the same fence character. An unclosed fence
  extends to the end of the body. Fence lines are not part of the block.
- Scan blocks in source order. For each eligible query choose the first block
  for which the cleaned block matches at least one error pattern below.
  If none matches, no long-error query exists for that issue.
- That first matching block is the only candidate for the issue. If its
  cleaned length is `<= 256` characters (Python `len`), the query does not
  qualify; do not fall through to a later block.
- If more than 50 queries qualify across both repositories, take the first 50
  in ascending `(repository, issue number)` order and report the cap.

## Error patterns

Patterns are Python regular expressions applied to the cleaned block. Flags
are part of each pattern exactly as written.

| purpose | regex |
|---|---|
| traceback | `(?i)\btraceback\b` |
| error colon | `(?i)\berror\s*:` |
| name ending in Error/Exception | `\b[A-Za-z_][A-Za-z0-9_.]*?(?:Error|Exception)\b` |
| failed to | `(?i)\bfailed\s+to\b` |
| panicked at | `(?i)\bpanicked\s+at\b` |
| exit code | `(?i)\bexit\s+code\b` |

## Scoring

- Use the frozen final setting only: setting index 60, tokenizer B,
  title+body w=4, k1=1.6, b=0.75, Lucene scoring.
- The cleaned fenced block alone is the query text; do not add the issue
  title, the rest of the body, or an "error" prefix.
- Use the dev-v1 answer-key rules unchanged: earlier cluster members are
  correct, direct target separately, candidate creation time strictly earlier,
  same ranking/zero/rounding rule. Missing candidates are not invented.
- Score both Historical Replay and Current Snapshot, report per repository
  and pooled: Hit@1/3/5/10, MRR@10 and direct-target Hit@5. There is no new
  setting selection and no result enters the main comparison.
