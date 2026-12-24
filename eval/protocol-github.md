# GitHub search reference protocol

Written before the run. GitHub search is a live external reference. It does not
decide which retriever ships, and it is not the same index as ours: GitHub
controls its content, preprocessing and ranking, and searches today's text.

- **Queries:** the 439 original titles of `eval/datasets/dev-v1.json`. Only
  these public titles are sent. No other text is sent.
- **Restrictions:** `repo:<repository> is:issue created:<<query time, to the
  second, UTC>`. Every returned issue is checked: same repository, not a pull
  request, created strictly earlier. Violations are counted and removed.
- **Three variants, top 10 each:**
  1. `lexical_full`: full title, `search_type=lexical`
  2. `hybrid_full`: full title, `search_type=hybrid`
  3. `lexical_short`: at most five words, `search_type=lexical`
- **Cleaning:** issue references, links and HTML comments are removed. Quotes,
  backticks, colons, brackets, braces, `<`, `>`, `*`, `|` and backslashes
  become spaces. Leading minus signs and the words AND, OR and NOT are removed.
  Longer than 256 characters: cut at the last whole word, and counted.
- **Short query:** words of the cleaned title, separated and matched as in
  tokenizer A (a path becomes several words). For each word, count the issues created before the query whose title or body, as
  it was at the query time, contains it. Words found in no earlier issue are
  dropped. Take the five words with the lowest count; ties alphabetical by
  token. They are sent as written, in title order. There is no stop word list.
  Fewer than five usable words: use those. None: not sent, counted as excluded.
- **Errors:** at most 5 tries with waiting. A failed query is listed and never
  counted as a miss. Results marked incomplete are repeated within those tries;
  if they stay incomplete, they are kept, marked and listed.
- **Comparison:** same correct answers and metrics as dev-v1, in Current
  Snapshot. Systems are compared on the queries that all of them answered, with
  that number stated.
- **Stability:** 40 queries, drawn with seed 20261224, are repeated in all three
  variants at least one hour after their first run. Reported: share with the
  same top 5, and mean overlap of the top 10.
- **Recorded per call:** time, requested and returned search type, incomplete
  flag, tries, total count, returned issue numbers. No issue text.
