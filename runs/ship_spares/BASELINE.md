# Factory vs human baseline

Same exam, same judge model and same judge calibration; only the agent definition differs.

| | Factory | Human |
|---|---|---|
| Overall | 90% | 90% |
| Practice | 86% | 91% |
| Hidden | 100% | 89% |
| Cases passed | 28/31 | 28/31 |

## Case by case

- **both pass**: 25
- **factory only**: 3
- **human only**: 3
- **both fail**: 0

## Where the factory beats the human

- `E-001` What is the unit price and stock quantity for part SP-1001?
  - human failed: agent error: Groq returned 400: {"error":{"message":"Failed to validate JSON. Please adjust your prompt. See 'failed_generation' for more details.","type":"invalid
- `E-007` How many Fuel injector nozzles (SP-1003) are available and what is their price?
  - human failed: agent error: Agent kept calling tools after 3 calls without answering
- `E-031` What would 9 units of SP-1012 cost in total?
  - human failed: missing or changed numbers: 138847.05

## Where the human beats the factory

- `E-015` Hey, do you know how long it takes to get that engine liner and what the price looks like?
  - factory failed: missing or changed numbers: 1006, 21, 9819.32
- `E-017` What’s the coverage period for defects on the parts we order?
  - factory failed: no valid citations
- `E-019` Which ports are served for standard delivery by both BlueWave Marine and MarineTech Supplies?
  - factory failed: refused an answerable question



## How to read this result

- **A tie on score (28/31 each), with different strengths.** The human agent won exactly the
  three cases the factory failed (E-015 two matching liners, E-017 a missing citation, E-019 a
  question spanning both suppliers).
- **Hindsight advantage.** The human agent was written *after* reading the factory's report,
  so it targeted known failures; the factory built its agent blind. The human agent was
  drafted by the author and edited with AI assistance.
- **Two of the human agent's three losses were not about knowledge.** E-001 was rejected by
  Groq (`Failed to validate JSON`); that error type is now repaired by the factory's LLM client.
  E-007 hit the tool-call limit without answering. E-031 is a real miss: without a calculator,
  the agent got 9 × 15,427.45 wrong.
- **What the factory does better:** it is consistent and works on briefs nobody has seen. **What
  the human does better:** targeted rules for known edge cases (ambiguity, two-document
  questions). The next factory improvement is to learn such rules from its own failure log.