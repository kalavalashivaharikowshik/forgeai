# ForgeAI: The Agent That Builds Agents

Give ForgeAI a one-paragraph **brief** and a **folder of documents**. It autonomously builds a
working, tested AI agent (system prompt, retrieval config, tools, output contract), writes its
own exam, improves the agent (at most 3 iterations) and writes an **honest report**.

## Results (committed demos)

| Demo | Documents | Exam | Overall | Hidden* | Notes |
|---|---|---|---|---|---|
| `runs/ship_spares` | parts catalogue CSV + 2 supplier PDFs | 31 cases (incl. 3 code-computed calculations) | 90% | 100% | `csv_lookup` kept; `calculator` removed with evidence; 3 real failures reported |
| `runs/hr_policy` | 3 HR policy PDFs | 27 cases | 100% | 100% | guard turned 2 uncovered topics into refusals |

\*Hidden cases are never shown to the optimizer, so they give the honest score.
Start with each run's `REPORT.md`.

## Architecture: "Three Rooms and a Fact Ledger"

```
documents ──► Fact Ledger (atomic facts F-001…, each with its source)
                 │
brief ──► BUILDER ROOM  intake (≤5 questions) → groundability guard → agent generator
                 │
          EXAM ROOM     blind exam: answerable, ambiguous, multi-doc, out-of-scope
                 │      (+ calculations computed by code), practice/hidden split
                 │
          AUDIT ROOM    rules → calibrated LLM judge → diagnosis → targeted fix → rollback
                 │      → tool ablation (every tool must prove it is needed)
                 ▼
          AGENT PASSPORT  agent_final.json + passport.json + REPORT.md
```

**Principle: "LLM drafts, code enforces."** LLMs write drafts (questions, prompts, verdicts);
code checks everything that must be guaranteed: citations, numbers, tool choices, refusal
provenance, scope, budgets.

## How each requirement is met

| # | Requirement | Where |
|---|---|---|
| 1 | Intake interviewer (≤5 questions → requirements) | `builder/intake.py`; unattended by default, or `forge run --interactive` to answer the questions yourself in the terminal |
| 2 | Groundability guard | `builder/guard.py` → `grounding.json`; code overrules unstable verdicts |
| 3 | Agent generator, only needed tools | `builder/generator.py` (code-verified tools) + `optimizer/ablation.py` |
| 4 | Eval generator (20+, 4 categories, prompts committed) | `exam/`, prompts in `prompts/exam_*.md`; leak check; independent verifier |
| 5 | Judge with bias defences | `audit/`: deterministic rules first (citations, numbers, refusals); judge from a **different model family** than the agent (self-preference); one answer judged at a time with yes/no per key point, never A-vs-B, so classic position bias cannot arise (items share a batch of 8, a small stated limitation); calibration canaries incl. a verbose-but-correct and a wrong answer (verbosity); computed cases graded by rules only |
| 6 | Critic–optimizer loop | `optimizer/`: failures classified as retrieval miss / prompt defect / hallucination / wrong refusal; one targeted fix per iteration; accept only if strictly better; every change logged in `iteration_log.json` |
| 7 | Honest reporting | `passport/` writes `REPORT.md` by **code** (no LLM): failures, limitations, under-tested documents, warnings |
| 8 | Runnable generic chat runner | `forge chat` (CLI) and `POST /runs/{name}/chat` (API) |
| 9 | Two full demonstrations | `runs/ship_spares`, `runs/hr_policy` (all artifacts committed) |

Stretch goals: token budget (`--token-budget`), human checkpoint (`forge run --approve`: review and
edit the requirements before generation), Streamlit web UI over a FastAPI backend.

## Setup (Windows, Python 3.11)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
```
Put your Groq key in `.env` (never commit it):
```
FORGEAI_LLM_PROVIDER=groq
FORGEAI_GROQ_API_KEY=your-key-here
```
Default models: factory `openai/gpt-oss-120b`, agent `openai/gpt-oss-20b`,
judge `qwen/qwen3.8-27b` (a different family from the agent, on purpose).
A local Ollama profile is included in `.env.example`.

> Environment variables override `.env`. If ForgeAI uses an old key, remove stale ones:
> `Get-ChildItem Env:FORGEAI* | Remove-Item`

## Usage

```powershell
# Build an agent from a brief and documents
forge run --docs data\demos\ship_spares\docs --brief-file data\demos\ship_spares\brief.txt --out runs\ship_spares

# Chat with a built agent
forge chat runs\ship_spares data\demos\ship_spares\docs --ask "What does SP-1002 cost?" --trace

# Rebuild the report from a run's files (no LLM calls)
forge report runs\ship_spares data\demos\ship_spares\docs

# Start the API (interactive docs at /docs)
forge serve
```
`forge run --help` lists all options (for example `--overwrite`).

### Outputs of a run

| File | What it is |
|---|---|
| `run.json` | stage-by-stage manifest (time, tokens, status, error) |
| `requirements.json`, `intake_transcript.json` | what the agent must answer and refuse, and why |
| `grounding.json` | guard verdicts with supporting fact IDs |
| `agent_v*.json`, `agent_final.json` | every agent version ("genome") |
| `generation_report.json` | tool decisions with reasons |
| `evals.json`, `exam_report.json` | the exam and what was dropped |
| `eval_v*/`, `eval_final/` | results, traces, scorecard, judge calibration |
| `iteration_log.json`, `ablation.json` | every fix attempt and every tool verdict |
| `passport.json`, `REPORT.md` | the honest summary |

## Web UI

```powershell
# terminal 1: the API
python -m forgeai serve
# terminal 2: the UI (opens http://localhost:8501)
python -m streamlit run frontend/app.py
```
Pages: **Runs** (all runs) · **Build** (upload documents, write a brief, watch live progress) ·
**Report** (score cards, scope, failures, tools, exam, warnings) · **Chat** (talk to an agent,
with sources). Install with `pip install -e ".[dev,ui]"`. `python -m forgeai` works anywhere
`forge` does.

## Honesty notes

- **No outputs are hardcoded.** Every score in `runs/` comes from a real factory run.
- The HR demo scores 100%. On a 27-case auto-generated exam over short policy documents, that
  means "no failures found", not "flawless"; the passport says so automatically.
- A few grading rules were added after demo failures (number words, "out of stock" = 0). They
  are generic, but were tuned on these demos; this is stated in every report.
- The committed demos were produced just before two prompt-wording cleanups (neutral examples
  instead of demo column names). Re-running reproduces them with the new wording.

## Cost and rate limits

One full run uses about **130–170K tokens**. Groq's free tier allows about 200K tokens per
model per day, so plan about **one full run per day per account**.

- Waits are printed (`Groq rate limit: waiting 7s…`).
- If the daily limit is reached, the run **stops with a clear message** instead of producing
  a misleading report. Finished LLM calls are cached in `.cache/`, so a re-run resumes cheaply.
- `python scripts\check_groq.py` checks whether a realistic call fits right now.

## Tests

```powershell
pytest            # 237 hermetic tests, no network, no API key needed
pytest -m live    # optional live tests against the configured provider
ruff check .
```

## Known limitations

- Facts come from rule-based sentence splitting; PDF headings are detected heuristically.
- Citations are chunk-level, so "cited facts" may include facts the answer did not use.
- Hidden sets are small (8–9 cases): one case moves the hidden score by about 11 points.
- Scores are estimates: the exam, the agent and the judge all use LLMs.
- A rule in a prompt is a request, not a guarantee (for example "list every matching record").
  Guarantees live in code.

## Lessons learned

Running the factory on real data found bugs that unit tests could not:
measurement errors ("six" vs "6", "not in stock" vs 0) were as common as agent errors;
an LLM guard gave different verdicts on different days (now overruled by code); a native
tool call crashed answers (now repaired); silent rate-limit waits looked like hangs (now
announced and stopped); a rate-limit outage once produced a confident 0% report (now the run
stops when an evaluation is unusable). Each fix is pinned by a regression test with the real
failing input.