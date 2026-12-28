# Final evaluation

One evaluation, made once, with settings that were fixed before its data were
fetched. Its only question: does Semantic Search stay the default search method,
or does Keyword Search replace it?

## Result

**Semantic Search stays the default.** The rule for this decision was written
before the data were fetched: it stays if its pooled hit rate is higher and no
repository is worse by more than three percentage points.

**A clear superiority is not shown for titles alone.** The 95% interval of the
main comparison includes zero. The evaluation shows no clear difference there,
and it does not prove that both methods are equally good.

A hit means: an earlier issue of the same duplicate group is among the first
five results.

| Query | Queries | Semantic Search | Keyword Search | Difference | 95% interval |
| --- | ---: | ---: | ---: | ---: | --- |
| Title only (main comparison) | 322 | 153 (47.5%) | 137 (42.5%) | +5.0 points | −0.6 to +10.4 |
| Title and description | 321 | 191 (59.5%) | 130 (40.5%) | +19.0 points | +13.2 to +24.8 |

The second comparison could count as a confirmed result only if the main one
did. It is therefore supporting evidence, although its interval lies above zero.

| Difference in points | Title only | 95% interval | Title and description | 95% interval |
| --- | ---: | --- | ---: | --- |
| `microsoft/playwright` | +6.2 (58 : 51 of 113) | −2.7 to +14.5 | +17.0 (68 : 49 of 112) | +7.3 to +26.7 |
| `pydantic/pydantic` | 0.0 (51 : 51 of 106) | −11.2 to +11.1 | +25.5 (73 : 46 of 106) | +14.2 to +36.9 |
| `vitejs/vite` | +8.7 (44 : 35 of 103) | +0.9 to +17.0 | +14.6 (50 : 35 of 103) | +4.9 to +24.2 |

## All systems

For information only; nothing was decided with these numbers. The hybrid
combines both methods and is not offered by the page.

| Number of hits | First result | First 3 | First 5 | First 10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Title only (322)** | | | | | |
| First BM25 baseline | 80 | 118 | 131 | 153 | 0.319 |
| Keyword Search | 87 | 123 | 137 | 157 | 0.337 |
| Semantic Search | 94 | 134 | 153 | 175 | 0.370 |
| Hybrid | 93 | 136 | 153 | 186 | 0.373 |
| **Title and description (321)** | | | | | |
| First BM25 baseline | 80 | 110 | 124 | 143 | 0.306 |
| Keyword Search | 85 | 117 | 130 | 148 | 0.326 |
| Semantic Search | 122 | 165 | 191 | 209 | 0.467 |
| Hybrid | 119 | 168 | 180 | 209 | 0.461 |

### Long error messages

Semantic Search was weaker on queries that contain a long error message. 58
queries qualified. A rule fixed before the data were fetched limits this group
to 50, so 50 were scored:

| Hits among the first five | Queries | Semantic Search | Keyword Search | Hybrid |
| --- | ---: | ---: | ---: | ---: |
| `pydantic/pydantic` | 36 | 11 | 16 | 18 |
| `microsoft/playwright` | 8 | 3 | 2 | 4 |
| `vitejs/vite` | 6 | 1 | 1 | 1 |
| **All** | **50** | **15** | **19** | **23** |

Most of these queries come from pydantic, and the whole difference comes from
there. The group is small and unevenly divided, so it does not say how the
methods compare on error messages of other repositories. The development data
showed the same direction (12 and 14 of 35).

## Speed

Time from the text of a title to ten results, with model and indexes loaded, on
Linux (ARM64, 2 processors, no graphics processor, virtual machine):

| | Median | 95% of the searches within |
| --- | ---: | ---: |
| Semantic Search | 103 ms | 125 ms |
| Keyword Search | 1.0 ms | 2.2 ms |
| Hybrid | 177 ms | 340 ms |

The measurement held both evaluated models and all three repositories in memory
at once and needed 3.85 GB; a machine with 4 GB in total was not enough for it.
The page loads one model. This measurement was not repeated on an x86-64
processor; the times of a complete installation there are in
[`docs/install.md`](../install.md#where-this-was-checked).

These times are not the full waiting time in the page. Loading the model,
reading the evidence from the database, the rest of the server's work and
drawing the page are not included.

## Method

- **Data.** All issues of three repositories that were not used to choose the
  settings, fetched on 2026-12-27: 18,877 (playwright), 9,002 (vite) and 5,883
  (pydantic).
- **Queries.** Every issue that GitHub links as a duplicate of another issue of
  the same repository and that has an earlier issue in its duplicate group. No
  query was selected by hand.
- **No look into the future.** For each query, only issues that existed before it
  are searched, with the text they had at that moment. Where GitHub does not keep
  an older text, that text counts as unknown.
- **Intervals.** Bootstrap with 10,000 draws of duplicate groups inside each
  repository.
- **Order.** Rules, code and settings were signed first, then the data were
  fetched, then the data set was signed, then everything was scored once.
- **Checks.** A second program that shares no code gave the same first correct
  rank and the same first ten results in all 5,144 rows.

The full rules are in [`eval/protocol-r6.md`](../../eval/protocol-r6.md), the
signed records in `eval/r6-protocol-freeze.json` and
`eval/r6-dataset-freeze.json`.

## An earlier attempt that does not count

This evaluation did not run through without interruption. A first acquisition on
2026-12-25 and 26 failed and was discarded before anything was scored.

- One playwright issue contains the character U+0000, which PostgreSQL cannot
  store. The import stopped there.
- The script that started the import repeated it after every failure: 40 attempts
  in about 28 hours. At most 15,401 of 18,863 issues were stored. It should have
  stopped at the first failure.
- The database error printed issue text into a private log. The affected import
  and database error messages were changed to leave out issue text, and
  regression tests check this.
- Until then only counts, states, times and the kind of the error had been seen.
  No data set, vector, ranking or hit existed. The other two repositories had not
  been accessed.
- The stored data of that attempt were not used. The code was corrected, the
  rehearsal on the development data was repeated with the same result, and one
  new acquisition into an empty database was approved. It ran once, without a
  pause or a failed issue.

The rules of the evaluation did not change. The signed account is
[`eval/r6_void/deviation-1.json`](../../eval/r6_void/deviation-1.json).

The import replaces U+0000 and incomplete character pairs by U+FFFD. In the final
data, 19 issues of playwright, 19 of vite and 1 of pydantic contain U+FFFD. This
is an upper bound for the affected issues, because authors can use that character
themselves. How many characters the import replaced was not recorded.

## Limits

- GitHub's duplicate links are the answer key. A similar issue without a link
  counts as a miss.
- About 100 queries per repository, and only repositories of developer tools.
- The embedding models were trained by others on public data. Whether issues of
  these repositories were among them is unknown. Keyword Search cannot have this
  advantage.
- For 11 issues the stored history does not lead to the current text and the
  reason is not known. Their description counts as unknown from that moment on.
  The reconstruction of older texts is therefore careful, but not complete.
