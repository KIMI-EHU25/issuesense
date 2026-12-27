# Evaluation records

This folder holds the protocols, evaluation scripts, dataset and decision
records, and supporting notes for the retrieval evaluations and the evidence
audits. It is a record of research checks, not part of the installed package.
Some names below are historical round labels; the table gives their plain
meanings.

| Round | Plain meaning | Protocol | Frozen? |
| --- | --- | --- | --- |
| r0 | the initial BM25 baseline | no separate protocol file; its one baseline setting is described in `protocol-r2a.md` | no separate protocol; not frozen |
| r2a | the BM25 evaluation | `protocol-r2a.md` | frozen before the first dev-v1 run |
| r2a1 | the corrected BM25 evaluation | `protocol-r2a1.md` | frozen before any B2 score |
| r2b | the dense and hybrid evaluation | `protocol-r2b.md` | frozen before any dense or hybrid score |
| r2c | the dense product-readiness checks | no separate protocol file; see `docs/retrieval.md` and the `r2c_*` scripts | no separate protocol; not frozen |
| r3_2 | the evidence confirmation audit | `r3_2_audit/protocol.md` | final freeze |
| r6 | the final evaluation | `protocol-r6.md` | frozen before the data were fetched: `r6-protocol-freeze.json`; data set frozen before the score: `r6-dataset-freeze.json` |

`protocol-github.md` is a separate written reference protocol for live GitHub
search; it decides no system and is not one of the rounds above.

The protocols mention roles. Product Owner: a person. Manager, Workers and
Advisor: AI systems with separate conversations.

To read a protocol, start with its heading and status lines: they say what was
fixed before a score and whether a freeze was made. Then read the fixed input,
settings and decision sections in order. A result counts only for the protocol
version and frozen inputs it names. Freeze records state the exact code commit,
protocol hash and input hashes; a protocol marked not frozen has no result on
that basis.

The result of the final evaluation is in
[`docs/evaluation/final-evaluation.md`](../docs/evaluation/final-evaluation.md).
Its records name commit `999d70d` on the branch `r6-final`. The code of that
commit was used for the run; later changes of wording in this branch are not
covered by the records. `r6_void/` holds the freeze of a first attempt that does
not count and the signed account of what happened (`deviation-1.json`, which the
records name by its original place `docs/evaluation/r6-deviation-1.json`).
