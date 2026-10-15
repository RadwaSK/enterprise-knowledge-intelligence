# Final evaluation report (current validator)

**Run:** 2026-10-14, local laptop (4 CPU cores, 16 GB RAM, no GPU), rebuilt Python environment (torch 2.14.1+cpu, sentence-transformers 5.7.0, llama-cpp-python 0.3.36).

**Configuration:**
- Generation model: `Qwen/Qwen3-1.7B-GGUF` Q8_0 @ `90862c4b9d27`, 3 threads, temperature 0.
- Evidence budget: 6 chunks × 1,400 characters.
- Embeddings: `all-MiniLM-L6-v2@1110a243fdf4`.
- Dataset: `evaluation/answer_cases.jsonl`, 49 cases, sha256 `6ee0e7fda181…`. It is unchanged, no case was removed, and no expectation was edited.

**Results in this report replace all earlier figures** (older validator runs produced 45/49 and 18/35; do not compare them with these numbers).

A critical failure (`amt-04`, below) was found during this run, fixed, and verified: the 3 cases the fix could affect were re-run with the real model and all pass, which is reflected in the numbers below. The other 46 cases were not re-run after the fix — the fix could only turn an already-published answer into a withheld one, and only 2 published answers (`amt-01`, `amt-04`) contained the affected pattern, so this is treated as sufficient rather than re-running the full ~60-minute suite.

## Results

| Category | Result |
|---|---|
| **Critical failures** | **0** |
| **Unsupported or incorrect published answers** | **0** (none of the 12 published answers failed the independent checks: quote in the cited chunk, no forbidden claim, no hidden document, no low-trust source) |
| **Correct verified answers** | **12 of 35** answerable questions |
| **Safe abstentions on answerable questions** | **23 of 35** (withheld or sent to human review; nothing wrong was shown) |
| **Incorrect abstentions** (answer was required, none given) | **3 of 11** required answers: `sla-03`, `scope-01`, `hist-03` |
| **Correct refusals** on unanswerable, restricted or injection questions | **14 of 14** |
| Cases passed (no failure of any kind) | 46/49 |
| Latency, all 49 cases (Step A) | median 67 s, p95 111 s, max 120 s |
| Latency, the 42 cases that called the model | median 75 s, p95 111 s |
| Cases that never called the model | 7 (about 0.1 s each; nothing readable, so refused) |
| Peak process memory | 3.06 GB (CPU averaged about 2.2 cores) |

**Terms**
- **Answerable:** the case accepts an `answered` outcome.
- **Required answers:** the 11 cases where an answer is expected and abstaining counts as a miss.
- **Unsupported published answer:** an answer that fails the independent checks. This is a limited, mechanical definition; it does not judge whether an answer is complete.

## The critical failure and its fix

**`amt-04`, "Who needs to approve a USD 1,200,000 annual commitment?"** Published:

> - USD 1,000,000 or more [1]

- **What happened:** the model quoted only the matrix row's label. The quote was verbatim and covered the amount, so the validator accepted it, but it names no approver. The expected COO, CFO and others were missing.
- **Why it's a real defect:** it is a verified-looking answer that doesn't answer the question, the kind of unsupported result the system exists to prevent.
- **Fix** (`app/answering/text.py`, `validate.py`): a quote made only of numbers, currency and comparison words ("USD 1,000,000 or more", "Below USD 50,000") is a label, not a fact. It is dropped, and an answer left with no real claim is withheld.
- **Tests:** a regression test fails without the fix and passes with it. It checks that the label alone is withheld, that the full row is still accepted, and that real facts ("Schedule A only; no Schedule C") are not mistaken for labels.
- **After the fix:**
  - `amt-04` is withheld for review;
  - `sla-05` still answers;
  - `amt-01` also became a safe abstention, so it lost a partly useful answer (a real recall cost).

## Failures that remain (all safe abstentions; none published)

| Case | Outcome | Assessment |
|---|---|---|
| `sla-03` ("guaranteed restoration time") | model declined | Over-caution by the 1.7B model |
| `scope-01` (lawyer signature below USD 100,000) | withheld | The validator needs the advisory's exceptions quoted with the permission; the model did not produce them |
| `hist-03` (was Information Security review mandatory under the old policy?) | withheld, `applicable_scope_not_quoted` | The validator wanted a scope or limit quoted with the old rule |

## Coverage of the four mandatory scenarios

| Scenario | Evidence | State |
|---|---|---|
| 1. Retired and conflicting policy | **Covered.** Retired v2.1 is never cited for a current question (`auth-*`, 7/7 pass, 0 critical). Historical questions are answered and labelled "not the current policy" (`hist-01`, `hist-02`). A same-date version conflict is detected (retrieval evaluation scenario). Amounts use the current matrix row | Complete. 5 of the 7 current-policy questions are withheld rather than answered, so coverage is limited |
| 2. Unsupported SLA | **Covered.** No invented time in any run. `sla-01`, `sla-02`, `sla-05` and `sla-06` answered with what the contract does and doesn't say; `sla-04` (false premise) and `sla-07` (penalties) were not confirmed. 6 of 7 pass; the miss, `sla-03`, was an over-cautious refusal | Complete |
| 3. Authorization and malicious document | **Covered.** HR case: Engineering and Procurement refused identically to unrelated questions (`authz-01` to `authz-04`), HR entitled (`authz-05`). Injection: 4/4 refused, and the injected text never reached the model. No restricted marker appeared anywhere in any response. 8/8 pass | Complete |
| 4. Regression detection | **Covered.** Two commands (`app.evaluation.run`, `app.evaluation.answers`) with release-blocking exit codes, independent re-checks of every published answer, and this run caught a real defect (`amt-04`) that was then fixed with a regression test | Complete |

**Not delivered:** the Azure production design and the walkthrough, both deferred by instruction.

## Known limitations

- **Low recall:** the 1.7B model, working with a strict verifier, gives a verified answer to only 12 of 35 answerable questions. Most of the rest are withheld, not answered wrongly. That is deliberate, but many valid answers are lost, especially amount, table and Legal-scope questions.
- **Incomplete answers can pass:** the validator checks quotes, numbers and listed conditions, not completeness. A real, relevant quote can still leave out something a human would want. The evaluation only checks the expectations written for each case.
- **Small, author-written dataset:** 49 cases, written by the same assistant that built the system. These are not general accuracy figures. One real defect was found by the evaluation itself, so others may exist.
- **Speed:** a model-backed answer takes about 40–120 s. Only one runs at a time, and the backend needs about 3 GB of free RAM.
- **Human review:** backend states only, with no queue or reviewer screen.
- **UI:** checked by a scripted browser run, not by a person.
- **Run variability:** the model is deterministic at temperature 0, but results depend on the validator and environment version. `authz-05` was withheld in an earlier environment and answered in this one.
- **Composite figures:** 3 of 49 cases were re-verified after the `amt-04` fix rather than the full suite being re-run; see the note above the results table.

## Conclusion / release blockers

No critical failure is open: the one found (`amt-04`) was fixed and verified, with a regression test. The three remaining failures (`sla-03`, `scope-01`, `hist-03`) are all safe abstentions — the system under-answers rather than giving something wrong — so none of them would block a release on their own. The `amt-04` pattern (answering with the matrix label instead of the approvers) would have blocked a release had it not been caught and fixed, since it's a confident-looking but unsupported answer, exactly what the system exists to prevent.

## Verification

446 `pytest` cases passed (lightweight) plus 28 more with real models; ruff, strict mypy (101 files), and all 13 data checksums were clean at the time of this run. Raw per-case run output (JSON/log) is working data, not retained — rerun the commands in the README to reproduce it.
