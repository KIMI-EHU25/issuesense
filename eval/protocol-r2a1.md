# R2a1 evaluation protocol — tokenizer correction

This protocol corrects the tokenizer implementation after the r2a scores were
seen. The B2 splitting rule was part of the originally written R2a rule,
before those scores; the r2a tokenizer B did not implement it because it
split at digit boundaries. The Manager identified that error during review.
Both the r2a result and this r2a1 result are reported separately; r2a is not
replaced or hidden.

Everything is exactly as in `eval/protocol-r2a.md` (dataset, queries,
candidate filters, cleaning, word pattern, indexing, ranking, metrics,
bootstrap, sensitivity, selection, comparisons and outputs), except:

1. The settings use tokenizers **A and B2** instead of A and B.
2. The setting order remains 72 entries in the same order: for each
   tokenizer (A, then B2), for index mode/title weight in ((title_body, 1),
   (title_body, 2), (title_body, 4), (title_only, None)), for k1 in
   (1.2, 0.9, 1.6), for b in (0.75, 0.5, 0.25).
3. The output directory is `runs/r2a1`; the final-setting file is
   `eval/final-setting-r2a1.json`.

Tokenizer B2 keeps the cleaning, whole-word pattern and whole-word stem of A.
It keeps the whole word always. It adds no parts when the word starts with one
or more digits, a dot and a digit, or with v/V directly followed by a digit. Otherwise
it splits at dots, underscores and hyphens, between a lower-case and an
upper-case letter, and before the last capital of a capital run followed by
a lower-case letter. A digit is neither upper nor lower case and no split is
made next to it. If more than one part results, every part is lower-cased and
stemmed and added after the whole word. Tokens A and B remain available to
repeat the r2a run.

This protocol file is committed before any B2 score is computed.
