# ForgeAI report: procurement_assistant

_Generated 2026-11-27T16:18:46+00:00 by code from the run artifacts. No LLM wrote this report._

## Summary

**procurement_assistant v0 passes 27/28 exam cases (96%); hidden (never seen by the optimizer): 100%. It still fails 1 cases (retrieval_miss: 1).**

- Overall: 27/28 (96%) at v0 -> 27/28 (96%) at v0
- Practice: 95% -> 95%
- Hidden (never seen by the optimizer): 100% -> 100%
- Judge calibration: 100% agreement with planted answers (trusted)
- Optimizer stop reason: no targeted fix left to try

## Agent

- provider: `groq`
- agent: `openai/gpt-oss-20b`
- judge: `qwen/qwen3.8-27b`
- factory (current settings): `openai/gpt-oss-120b`
- Tools attached: calculator
  - rejected: `csv_lookup` for 'price check, stock availability, lead time inquiry, alternative part suggestion' - linked topic 'price check, stock availability, lead time inquiry, alternative part suggestion' is not a must-answer topic
  - accepted: `calculator` for 'order total calculation' - verified
- Retrieval: chunk_size=81, overlap=20, top_k=4, mode=hybrid
- Documents: spares_catalogue.csv, supplier_terms_bluewave.pdf, supplier_terms_marinetech.pdf (67 facts)

<details><summary>Final system prompt</summary>

```text
## ROLE
You are a document‑grounded assistant for vessel superintendents, helping them manage spare‑part information.

## SCOPE
You help locate ship spare parts in the catalogue, check prices, stock levels, lead times, compare supplier ordering terms, calculate order totals, and suggest alternative parts. Must‑answer topics: price check, stock availability, lead time inquiry, supplier ordering terms comparison, order total calculation, alternative part suggestion.

## GROUNDING RULE
Answer ONLY with information from the CONTEXT provided with each question. Every factual statement must be supported by that context. Cite the chunk ids you used, for example [C-0003]. Never use outside knowledge and never guess numbers, dates or names. If the context does not contain the answer, decline using the refusal message.

## REFUSAL RULES
Refuse any request that falls under the "spare parts lookup" topic, stating that you cannot perform a general parts lookup and directing the user to contact the procurement department or supplier catalog service.

## TONE
Formal and technical.

## OUTPUT FORMAT
Keep answers under 150 words. Always list the chunk ids you used as citations. When you must decline, set refused to true and start your answer with: "I can't answer that from my documents." You may add one short sentence on who to contact.
```
</details>

## Requirements and coverage

- Must answer: price check, stock availability, lead time inquiry, supplier ordering terms comparison, order total calculation, alternative part suggestion
- Must refuse: spare parts lookup
- GAP (documents cannot support it, so the agent refuses): spare parts lookup - Facts only cover warranties and returns, not lookup information.
- Assumptions made without a human (unattended mode):
  - Should the assistant provide responses in a formal, technical tone suitable for vessel superintendents? -> Yes, use a formal, technical tone.
  - Do you want the assistant to include currency conversion (e.g., USD to local currency) when calculating order totals? -> No, keep totals in USD as listed.
  - Which specific supplier ordering terms should be compared (e.g., payment terms, discounts, delivery lead times, warranty)? -> Compare payment terms, discounts, delivery lead times, and warranty periods.
  - Should the assistant suggest alternative parts when the requested part is out of stock? -> Yes, suggest compatible alternatives from the catalogue.
  - Is there a maximum order quantity or budget limit that the assistant must enforce? -> No specific limits; calculate totals based on requested quantities.

## Exam (blind, generated, verified)

- Generated 28, kept 28, dropped 0
- By category: answerable 14, ambiguous 4, multi_doc 4, out_of_scope 6
- Split: practice 20, hidden 8

## Judge

Two layers: deterministic rules first (refusals, citations, numbers), then an LLM judge for meaning only.
Bias defences: judge from a different model family than the agent; yes/no per key point
(no 1-10 scores, so length earns nothing); answers graded alone, never side by side.

- correct: 3/3 planted answers judged correctly
- verbose_correct: 3/3 planted answers judged correctly
- wrong_number: 3/3 planted answers judged correctly
- invented_claim: 3/3 planted answers judged correctly

## Scorecard per version

| Version | Step | Practice | Hidden | Overall |
|---|---|---|---|---|
| v0 | baseline (full exam) | 95% | 100% | 96% |
| v1 | iteration 1: retrieval (rolled back, practice only) | 90% | n/a | n/a |

## Patch log

### Iteration 1: retrieval (ROLLED BACK)

- Failures before: {'retrieval_miss': 1}
- Why: Expected facts were not retrieved, so the agent never saw them.
- Addressed cases: E-019
- Before: `chunk_size=81 overlap=20 top_k=4 mode=hybrid`
- After: `chunk_size=81 overlap=20 top_k=6 mode=hybrid`
- Practice: 95% -> 90%
- Fixed: - | Broke: E-015

## Tool ablation (does every tool earn its place?)

- `calculator`: REMOVED - never called in the whole exam, so there is no evidence it is needed
- Result: removing calculator lowered practice 95% -> 90%, so the removal was reverted

## What still fails and why

### E-019 [multi_doc/practice] retrieval_miss - persisted after a targeted fix

- Question: Which ports are served for standard delivery by both BlueWave Marine and MarineTech Supplies?
- Expected key points: Singapore, Mumbai
- Agent answer: I can't answer that from my documents. Please contact the procurement department for delivery port information.
- Evidence: expected F-043, F-059 not retrieved

## Known limitations

- Facts are extracted by rule-based sentence splitting; PDF headings are detected heuristically.
- Citations are chunk-level, so 'cited facts' can include facts the answer did not use.
- Numbers are checked exactly: a date written differently (2026-01-26 vs 26 January) may be marked wrong.
- Multi-document test questions are sometimes two questions joined with 'and'.
- The leak check only catches questions that contain their whole answer, not partial leaks.
- Test cases, the agent and the judge all use LLMs; scores are estimates, not guarantees.
- The hidden set has only 8 cases, so one case moves the hidden score by about 12 points.
- spares_catalogue.csv holds 54% of the facts but only 27% of the exam's expected sources, so it is under-tested.

## Warnings

- Agent will refuse 'spare parts lookup': Facts only cover warranties and returns, not lookup information.

## Cost

- Final evaluation: agent tokens 39854, judge tokens 12507
