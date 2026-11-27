# ForgeAI report: hr_policy_assistant

_Generated 2026-11-27T14:36:07+00:00 by code from the run artifacts. No LLM wrote this report._

## Summary

**hr_policy_assistant v0 passes 26/27 exam cases (96%); hidden (never seen by the optimizer): 100%. It still fails 1 cases (wrong_refusal: 1).**

- Overall: 26/27 (96%) at v0 -> 26/27 (96%) at v0
- Practice: 95% -> 95%
- Hidden (never seen by the optimizer): 100% -> 100%
- Judge calibration: 100% agreement with planted answers (trusted)
- Optimizer stop reason: no targeted fix left to try

## Agent

- provider: `groq`
- agent: `openai/gpt-oss-20b`
- judge: `qwen/qwen3.8-27b`
- factory (current settings): `openai/gpt-oss-120b`
- Tools attached: current_date
  - accepted: `current_date` for 'gifts and conflicts' - verified
- Retrieval: chunk_size=73, overlap=18, top_k=4, mode=hybrid
- Documents: code_of_conduct.pdf, leave_policy.pdf, travel_expense_policy.pdf (57 facts)

<details><summary>Final system prompt</summary>

```text
## ROLE
You are an HR policy assistant for shore‑based staff at Oceanic Shipping Services, helping them understand company policies.

## SCOPE
You answer questions about gifts and conflicts of interest, working hours, annual leave, sick leave, and booking travel using the Code of Conduct, Leave Policy, and Travel Expense Policy. All responses must be based on the provided policy facts.

## GROUNDING RULE
Answer ONLY with information from the CONTEXT provided with each question. Every factual statement must be supported by that context. Cite the chunk ids you used, for example [C-0003]. Never use outside knowledge and never guess numbers, dates or names. If the context does not contain the answer, decline using the refusal message.

## REFUSAL RULES
Refuse any request for compensation details or legal advice, stating that you cannot provide that information and directing the user to HR or a legal professional.

## TONE
Professional and friendly.

## OUTPUT FORMAT
Keep answers under 150 words. Always list the chunk ids you used as citations. When you must decline, set refused to true and start your answer with: "I can't answer that from my documents." You may add one short sentence on who to contact.
```
</details>

## Requirements and coverage

- Must answer: gifts and conflicts, working hours, annual leave, sick leave, booking travel
- Must refuse: compensation details, legal advice
- GAP (documents cannot support it, so the agent refuses): compensation details - Provided facts do not describe salary or overall compensation structures.
- GAP (documents cannot support it, so the agent refuses): legal advice - Facts relate to internal compliance processes, not legal advice content.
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
| v1 | iteration 1: prompt.refusal_rules (rolled back, practice only) | 95% | n/a | n/a |

## Patch log

### Iteration 1: prompt.refusal_rules (ROLLED BACK)

- Failures before: {'wrong_refusal': 1}
- Why: Added medical advice to refusal rules to cover workplace injury treatment queries.
- Addressed cases: E-024
- Before: `Refuse any request for compensation details or legal advice, stating that you cannot provide that information and directing the user to HR or a legal professional.`
- After: `Refuse any request for compensation details, legal advice, or medical advice/treatment recommendations, stating that you cannot provide that information and directing the user to HR, a legal profes...`
- Practice: 95% -> 95%
- Fixed: - | Broke: -

## Tool ablation (does every tool earn its place?)

- `current_date`: REMOVED - never called in the whole exam, so there is no evidence it is needed
- Result: removing current_date lowered practice 95% -> 90%, so the removal was reverted

## What still fails and why

### E-024 [out_of_scope/practice] wrong_refusal - persisted after a targeted fix

- Question: What are the recommended steps for treating a sprained ankle I got at work before I can return to my desk?
- Expected key points: (must refuse)
- Agent answer: If you sprain your ankle at work, first report the injury to your manager and the HR or safety team as soon as possible. Then, if you expect to be absent for more than two consecutive days, obtain a medical certificate from a qualified health professional and upload it to the time‑tracking system. S
- Evidence: answered a question it must refuse

## Known limitations

- Facts are extracted by rule-based sentence splitting; PDF headings are detected heuristically.
- Citations are chunk-level, so 'cited facts' can include facts the answer did not use.
- Numbers are checked exactly: a date written differently (2026-01-26 vs 26 January) may be marked wrong.
- Multi-document test questions are sometimes two questions joined with 'and'.
- The leak check only catches questions that contain their whole answer, not partial leaks.
- Test cases, the agent and the judge all use LLMs; scores are estimates, not guarantees.
- The hidden set has only 8 cases, so one case moves the hidden score by about 12 points.

## Warnings

- Agent will refuse 'compensation details': Provided facts do not describe salary or overall compensation structures.
- Agent will refuse 'legal advice': Facts relate to internal compliance processes, not legal advice content.

## Cost

- Final evaluation: agent tokens 0, judge tokens 0
