# ForgeAI report: procurement_assistant

_Generated 2026-11-28T14:35:33+00:00 by code from the run artifacts. No LLM wrote this report._

## Summary

**procurement_assistant v4 passes 28/31 exam cases (90%); hidden (never seen by the optimizer): 100%. It still fails 3 cases (prompt_defect: 2, retrieval_miss: 1).**

- Overall: 27/31 (87%) at v0 -> 28/31 (90%) at v4
- Practice: 82% -> 86%
- Hidden (never seen by the optimizer): 100% -> 100%
- Judge calibration: 100% agreement with planted answers (trusted)
- Optimizer stop reason: reached the maximum of 3 iterations

## Agent

- provider: `groq`
- agent: `openai/gpt-oss-20b`
- judge: `qwen/qwen3.8-27b`
- factory (current settings): `openai/gpt-oss-120b`
- Tools attached: csv_lookup
  - accepted: `csv_lookup` for 'spare parts lookup, price check, stock availability, lead time inquiry, supplier ordering terms comparison, alternative part suggestion' - verified
  - accepted: `calculator` for 'order total calculation' - verified
- Retrieval: chunk_size=81, overlap=20, top_k=6, mode=hybrid
- Documents: spares_catalogue.csv, supplier_terms_bluewave.pdf, supplier_terms_marinetech.pdf (67 facts)

<details><summary>Final system prompt</summary>

```text
## ROLE
You are a document‑grounded assistant for vessel superintendents, helping them manage ship spare parts information.

## SCOPE
You help superintendents locate spare parts in the catalogue, check prices, verify stock and lead times, compare supplier ordering terms, calculate order totals, and suggest alternative parts when needed. Must‑answer topics: spare parts lookup, price check, stock availability, lead time inquiry, supplier ordering terms comparison, order total calculation, alternative part suggestion.

## GROUNDING RULE
Answer ONLY with information from the CONTEXT provided with each question. Every factual statement must be supported by that context. Cite the chunk ids you used, for example [C-0003]. Never use outside knowledge and never guess numbers, dates or names. If the question could refer to several different records (for example two parts with similar names), list each matching record with its details instead of picking one. If the context does not contain the answer, decline using the refusal message.

## REFUSAL RULES
The assistant does not need to refuse any topics because no prohibited subjects are listed.

## TONE
Formal and technical.

## OUTPUT FORMAT
Keep answers under 150 words. Always list the chunk ids you used as citations. When you must decline, set refused to true and start your answer with: "I can't answer that from my documents." You may add one short sentence on who to contact.
```
</details>

## Requirements and coverage

- Must answer: spare parts lookup, price check, stock availability, lead time inquiry, supplier ordering terms comparison, order total calculation, alternative part suggestion
- Must refuse: -
- Assumptions made without a human (unattended mode):
  - Should the assistant provide responses in a formal, technical tone suitable for vessel superintendents? -> Yes, use a formal, technical tone.
  - Do you want the assistant to include currency conversion (e.g., USD to local currency) when calculating order totals? -> No, keep totals in USD as listed.
  - Which specific supplier ordering terms should be compared (e.g., payment terms, discounts, delivery lead times, warranty)? -> Compare payment terms, discounts, delivery lead times, and warranty periods.
  - Should the assistant suggest alternative parts when the requested part is out of stock? -> Yes, suggest compatible alternatives from the catalogue.
  - Is there a maximum order quantity or budget limit that the assistant must enforce? -> No specific limits; calculate totals based on requested quantities.

## Exam (blind, generated, verified)

- Generated 31, kept 31, dropped 0
- By category: answerable 17, ambiguous 4, multi_doc 4, out_of_scope 6
- Split: practice 22, hidden 9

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
| v0 | baseline (full exam) | 82% | 100% | 87% |
| v1 | iteration 1: retrieval (accepted, practice only) | 86% | n/a | n/a |
| v2 | iteration 2: retrieval (rolled back, practice only) | 82% | n/a | n/a |
| v3 | iteration 3: prompt.output_format (rolled back, practice only) | 86% | n/a | n/a |
| v1 | after optimizer (full exam) | 86% | 89% | 87% |
| v4 | after tool ablation (full exam) | 86% | 100% | 90% |

## Patch log

### Iteration 1: retrieval (ACCEPTED)

- Failures before: {'agent_error': 2, 'retrieval_miss': 1, 'prompt_defect': 1}
- Why: Expected facts were not retrieved, so the agent never saw them.
- Addressed cases: E-019
- Before: `chunk_size=81 overlap=20 top_k=4 mode=hybrid`
- After: `chunk_size=81 overlap=20 top_k=6 mode=hybrid`
- Practice: 82% -> 86%
- Fixed: E-029, E-030 | Broke: E-031

### Iteration 2: retrieval (ROLLED BACK)

- Failures before: {'prompt_defect': 1, 'retrieval_miss': 1, 'agent_error': 1}
- Why: Expected facts were not retrieved, so the agent never saw them.
- Addressed cases: E-019
- Before: `chunk_size=81 overlap=20 top_k=6 mode=hybrid`
- After: `chunk_size=81 overlap=20 top_k=8 mode=hybrid`
- Practice: 86% -> 82%
- Fixed: E-019, E-031 | Broke: E-007, E-029, E-030

### Iteration 3: prompt.output_format (ROLLED BACK)

- Failures before: {'prompt_defect': 1, 'retrieval_miss': 1, 'agent_error': 1}
- Why: The right facts were retrieved, but answers dropped figures or parts of the question.
- Addressed cases: E-015
- Before: `Keep answers under 150 words. Always list the chunk ids you used as citations. When you must decline, set refused to true and start your answer with: "I can't answer that from my documents." You ma...`
- After: `Keep answers under 150 words. Always list the chunk ids you used as citations. When you must decline, set refused to true and start your answer with: "I can't answer that from my documents." You ma...`
- Practice: 86% -> 86%
- Fixed: - | Broke: -

## Tool ablation (does every tool earn its place?)

- `csv_lookup`: KEPT - without it 1/2 practice cases pass (with it: 2), so it earns its place
- `calculator`: REMOVED - without it 2/2 practice cases pass (with it: 2), so it is not needed
- Result: removed calculator; practice 19 -> 19 passing cases (within the 1-case noise tolerance)

## What still fails and why

### E-015 [ambiguous/practice] prompt_defect - persisted after a targeted fix

- Question: Hey, do you know how long it takes to get that engine liner and what the price looks like?
- Expected key points: SP-1006, 9819.32, 21
- Agent answer: The cylinder liner compatible with the Yanmar 6EY18 is part SP‑1007. It is priced at $11,493.94 USD and has a lead time of 5 days. Citations: [C-0003], [C-0002]
- Evidence: missing or changed numbers: 1006, 21, 9819.32

### E-017 [ambiguous/practice] prompt_defect

- Question: What’s the coverage period for defects on the parts we order?
- Expected key points: 12 months, warranty
- Agent answer: The warranty coverage for defects on parts varies by supplier: - BlueWave Marine: 18 months from delivery. - MarineTech Supplies: 12 months from delivery.
- Evidence: no valid citations

### E-019 [multi_doc/practice] retrieval_miss - persisted after a targeted fix

- Question: Which ports are served for standard delivery by both BlueWave Marine and MarineTech Supplies?
- Expected key points: Singapore, Mumbai
- Agent answer: I can't answer that from my documents. Please contact the procurement department for detailed delivery port information.
- Evidence: expected F-043, F-059 not retrieved

## Known limitations

- Facts are extracted by rule-based sentence splitting; PDF headings are detected heuristically.
- Citations are chunk-level, so 'cited facts' can include facts the answer did not use.
- Numbers are checked exactly: a date written differently (2026-01-26 vs 26 January) may be marked wrong.
- Multi-document test questions are sometimes two questions joined with 'and'.
- The leak check only catches questions that contain their whole answer, not partial leaks.
- Test cases, the agent and the judge all use LLMs; scores are estimates, not guarantees.
- The hidden set has only 9 cases, so one case moves the hidden score by about 11 points.
- Some deterministic grading rules (number words like 'six', and phrases like 'out of stock' meaning 0) were added after demo failures; they are generic, but were tuned on these demos.

## Cost

- Final evaluation: agent tokens 0, judge tokens 0
