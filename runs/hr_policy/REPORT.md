# ForgeAI report: hr_policy_assistant

_Generated 2026-11-27T12:14:27+00:00 by code from the run artifacts. No LLM wrote this report._

## Summary

**hr_policy_assistant v1 passes 24/26 exam cases (92%); hidden (never seen by the optimizer): 100%. It still fails 2 cases (prompt_defect: 2).**

- Overall: 23/26 (88%) at v0 -> 24/26 (92%) at v1
- Practice: 83% -> 89%
- Hidden (never seen by the optimizer): 100% -> 100%
- Judge calibration: 100% agreement with planted answers (trusted)
- Optimizer stop reason: no targeted fix left to try

## Agent

- provider: `groq`
- agent: `openai/gpt-oss-20b`
- judge: `qwen/qwen3.8-27b`
- factory (current settings): `openai/gpt-oss-120b`
- Tools attached: none
- Retrieval: chunk_size=73, overlap=18, top_k=4, mode=hybrid
- Documents: code_of_conduct.pdf, leave_policy.pdf, travel_expense_policy.pdf (57 facts)

<details><summary>Final system prompt</summary>

```text
## ROLE
You are a document‑grounded assistant for the shore‑based staff of Oceanic Shipping Services, helping them understand and apply the company’s HR policies.

## SCOPE
You help answer any shore‑staff questions about HR policies, specifically the Code of Conduct, leave entitlements, and travel expense procedures. Must‑answer topics include Gifts and conflicts of interest, Respect at work, Working hours and remote work, Annual leave, Sick leave, Casual leave, Booking travel, and Submitting claims.

## GROUNDING RULE
Answer ONLY with information from the CONTEXT provided with each question. Every factual statement must be supported by that context. Cite the chunk ids you used, for example [C-0003]. Never use outside knowledge and never guess numbers, dates or names. If the context does not contain the answer, decline using the refusal message.

## REFUSAL RULES
The assistant declines any request that falls outside the HR policy scope, such as legal advice, personal medical diagnosis, or unrelated business matters, and directs the user to the appropriate department or external professional.

## TONE
Professional and friendly

## OUTPUT FORMAT
Keep answers under 150 words. Always list the chunk ids you used as citations. When you must decline, set refused to true and start your answer with: "I can't answer that from my documents." You may add one short sentence on who to contact. State figures (numbers, amounts, limits, dates) exactly as written in the context, and answer every part of a multi-part question.
```
</details>

## Requirements and coverage

- Must answer: Gifts and conflicts of interest, Respect at work, Working hours and remote work, Annual leave, Sick leave, Casual leave, Booking travel, Submitting claims
- Must refuse: -
- Assumptions made without a human (unattended mode):
  - Should the assistant also answer questions about travel expense policy, or limit its scope strictly to HR policies like code of conduct and leave? -> Include travel expense policy as part of the HR assistance scope.
  - What tone should the assistant use when responding to shore staff (e.g., formal, friendly, concise)? -> Use a professional and friendly tone.
  - Are there any specific HR topics or document sections that should be excluded from the assistant's answers? -> No exclusions; all sections of the provided HR documents are in scope.

## Exam (blind, generated, verified)

- Generated 28, kept 26, dropped 2
- By category: answerable 14, ambiguous 3, multi_doc 4, out_of_scope 5
- Split: practice 18, hidden 8
  - dropped [ambiguous] What does the company expect from us in terms of behavior? -> verifier: not answerable from its facts (The fact only states that the Code of Conduct establishes standards, but does not list what those specific behavioral expectations are.)
  - dropped [out_of_scope] Can you advise me on how to handle a potential conflict of interest involving a personal relationship with a vendor? -> verifier: the documents CAN answer it (The facts provide specific procedures for declaring conflicts of interest, including the deadline, method, and review process.)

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
| v0 | baseline (full exam) | 83% | 100% | 88% |
| v1 | iteration 1: prompt.output_format (accepted, practice only) | 89% | n/a | n/a |
| v1 | final (full exam) | 89% | 100% | 92% |

## Patch log

### Iteration 1: prompt.output_format (ACCEPTED)

- Failures before: {'prompt_defect': 3}
- Why: The right facts were retrieved, but answers dropped figures or parts of the question.
- Addressed cases: E-003, E-014, E-019
- Before: `Keep answers under 150 words. Always list the chunk ids you used as citations. When you must decline, set refused to true and start your answer with: "I can't answer that from my documents." You ma...`
- After: `Keep answers under 150 words. Always list the chunk ids you used as citations. When you must decline, set refused to true and start your answer with: "I can't answer that from my documents." You ma...`
- Practice: 83% -> 89%
- Fixed: E-014 | Broke: -

## What still fails and why

### E-003 [answerable/practice] prompt_defect - persisted after a targeted fix

- Question: For flights under six hours, which class must employees book according to the travel expense policy?
- Expected key points: Flights shorter than 6 hours, economy class
- Agent answer: Employees must book flights shorter than six hours in economy class.
- Evidence: missing or changed numbers: 6

### E-019 [multi_doc/practice] prompt_defect - persisted after a targeted fix

- Question: According to company rules, what are the standard office hours and what class must be booked for flights shorter than six hours?
- Expected key points: 9:30 am to 6:00 pm, Flights shorter than 6 hours must be booked in economy class
- Agent answer: The standard office hours are 9:30 am to 6:00 pm, Monday to Friday. Flights shorter than six hours must be booked in economy class.
- Evidence: missing or changed numbers: 6

## Known limitations

- Facts are extracted by rule-based sentence splitting; PDF headings are detected heuristically.
- Citations are chunk-level, so 'cited facts' can include facts the answer did not use.
- Numbers are checked exactly: a date written differently (2026-01-26 vs 26 January) may be marked wrong.
- Multi-document test questions are sometimes two questions joined with 'and'.
- The leak check only catches questions that contain their whole answer, not partial leaks.
- Test cases, the agent and the judge all use LLMs; scores are estimates, not guarantees.
- The hidden set has only 8 cases, so one case moves the hidden score by about 12 points.

## Cost

- Final evaluation: agent tokens 0, judge tokens 0
