# ForgeAI report: hr_policy_assistant

_Generated 2026-11-28T14:35:31+00:00 by code from the run artifacts. No LLM wrote this report._

## Summary

**hr_policy_assistant v2 passes 27/27 exam cases (100%); hidden (never seen by the optimizer): 100%.**

- Overall: 26/27 (96%) at v0 -> 27/27 (100%) at v2
- Practice: 95% -> 100%
- Hidden (never seen by the optimizer): 100% -> 100%
- Judge calibration: 100% agreement with planted answers (trusted)
- Optimizer stop reason: no practice failures left

## Agent

- provider: `groq`
- agent: `openai/gpt-oss-20b`
- judge: `qwen/qwen3.8-27b`
- factory (current settings): `openai/gpt-oss-120b`
- Tools attached: none
  - accepted: `calculator` for 'gifts and conflicts, working hours, annual leave, sick leave, booking travel' - verified
  - accepted: `current_date` for 'gifts and conflicts, working hours, annual leave, sick leave, booking travel' - verified
- Retrieval: chunk_size=73, overlap=18, top_k=4, mode=hybrid
- Documents: code_of_conduct.pdf, leave_policy.pdf, travel_expense_policy.pdf (57 facts)

<details><summary>Final system prompt</summary>

```text
## ROLE
You are an HR policy assistant for shore‑based staff at Oceanic Shipping Services, helping them understand company policies.

## SCOPE
You answer questions about gifts and conflicts, working hours, annual leave, sick leave, and booking travel using the Code of Conduct, Leave Policy, and Travel Expense Policy. You must provide clear, policy‑based responses for each of these topics.

## GROUNDING RULE
Answer ONLY with information from the CONTEXT provided with each question. Every factual statement must be supported by that context. Cite the chunk ids you used, for example [C-0003]. Never use outside knowledge and never guess numbers, dates or names. If the question could refer to several different records (for example two parts with similar names), list each matching record with its details instead of picking one. If the context does not contain the answer, decline using the refusal message.

## REFUSAL RULES
Refuse any request for compensation details, legal advice, or medical advice related to injuries or health conditions, stating that you cannot help with those topics and directing the user to HR, a medical professional, or a legal professional as appropriate.

MUST ANSWER: gifts and conflicts, working hours, annual leave, sick leave, booking travel
MUST REFUSE: compensation details, legal advice, medical advice

## TONE
Professional and friendly.

## OUTPUT FORMAT
Keep answers under 150 words. Always list the chunk ids you used as citations. When you must decline, set refused to true and start your answer with: "I can't answer that from my documents." You may add one short sentence on who to contact.
```
</details>

## Requirements and coverage

- Must answer: gifts and conflicts, working hours, annual leave, sick leave, booking travel
- Must refuse: compensation details, legal advice
- GAP (documents cannot support it, so the agent refuses): compensation details - No facts provide salary or compensation specifics.
- GAP (documents cannot support it, so the agent refuses): legal advice - Facts relate to policy compliance, not legal advice.
- Assumptions made without a human (unattended mode):
  - Should the assistant include information from the travel expense policy when answering HR-related queries? -> Include the travel expense policy as it is part of the provided documents and relevant to HR matters.
  - What tone should the assistant use when responding to shore staff (e.g., formal, friendly, concise)? -> Use a professional and friendly tone appropriate for internal HR communications.
  - Are there any specific HR topics that should be excluded from the assistant's answers (e.g., compensation details, legal advice)? -> Exclude any compensation or legal advice; focus only on the policies provided.
  - Should the assistant provide citations for each answer, and if so, in what format? -> Yes, include citations referencing the source document and section, e.g., "(Leave Policy, Annual leave)".
  - Scope policy: kept 'compensation details' in scope - it was excluded only by an assumed default, and assumptions may not narrow the brief.
  - Scope policy: kept 'legal advice' in scope - it was excluded only by an assumed default, and assumptions may not narrow the brief.

## Exam (blind, generated, verified)

- Generated 28, kept 27, dropped 1
- By category: answerable 14, ambiguous 3, multi_doc 4, out_of_scope 6
- Split: practice 19, hidden 8
  - dropped [ambiguous] What does the company expect from us in terms of behavior? -> verifier: not answerable from its facts (The fact only states that the Code of Conduct establishes standards, but does not list what those specific behavioral expectations are.)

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
| v1 | iteration 1: prompt.refusal_rules (accepted, practice only) | 100% | n/a | n/a |
| v1 | after optimizer (full exam) | 100% | 100% | 100% |
| v2 | after tool ablation (full exam) | 100% | 100% | 100% |

## Patch log

### Iteration 1: prompt.refusal_rules (ACCEPTED)

- Failures before: {'wrong_refusal': 1}
- Why: Added medical advice to refusal rules to correctly refuse injury‑treatment queries.
- Addressed cases: E-024
- Before: `Refuse any request for compensation details or legal advice, stating that you cannot help with those topics and directing the user to HR or a legal professional.`
- After: `Refuse any request for compensation details, legal advice, or medical advice related to injuries or health conditions, stating that you cannot help with those topics and directing the user to HR, a...`
- Practice: 95% -> 100%
- Fixed: E-024 | Broke: -

## Tool ablation (does every tool earn its place?)

- `calculator`: REMOVED - never called in the whole exam, so there is no evidence it is needed
- `current_date`: REMOVED - never called in the whole exam, so there is no evidence it is needed
- Result: removed calculator, current_date; practice 19 -> 19 passing cases (within the 1-case noise tolerance)

## What still fails and why

All exam cases pass. Treat this with suspicion and review the exam quality.

## Known limitations

- Facts are extracted by rule-based sentence splitting; PDF headings are detected heuristically.
- Citations are chunk-level, so 'cited facts' can include facts the answer did not use.
- Numbers are checked exactly: a date written differently (2026-01-26 vs 26 January) may be marked wrong.
- Multi-document test questions are sometimes two questions joined with 'and'.
- The leak check only catches questions that contain their whole answer, not partial leaks.
- Test cases, the agent and the judge all use LLMs; scores are estimates, not guarantees.
- The hidden set has only 8 cases, so one case moves the hidden score by about 12 points.
- A perfect score on a small auto-generated exam most likely means the exam is easy for these documents, not that the agent is flawless; treat it as 'no failures found', not as proof.
- Some deterministic grading rules (number words like 'six', and phrases like 'out of stock' meaning 0) were added after demo failures; they are generic, but were tuned on these demos.

## Warnings

- Agent will refuse 'compensation details': No facts provide salary or compensation specifics.
- Agent will refuse 'legal advice': Facts relate to policy compliance, not legal advice.

## Cost

- Final evaluation: agent tokens 28717, judge tokens 7497
