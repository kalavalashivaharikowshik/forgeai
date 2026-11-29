# ForgeAI: The Agent That Builds Agents

**Live demo:** https://forgeai-llm.streamlit.app/ (shared and public: anything you upload or
build there is visible to other visitors, so use non-confidential documents. Building an agent
uses the shared Groq budget, so one run may be all it allows per day.)

**🎬 Demo video:** [Watch the 7-minute walkthrough](https://github.com/kalavalashivaharikowshik/forgeai/releases/download/v1.0/forgeai-demo.mp4)

## 🎬 Demo video



https://github.com/user-attachments/assets/96911fa9-9a0a-4532-bfad-382dc26e0e50



Give ForgeAI a one-paragraph **brief** and a **folder of documents**. It autonomously builds a
working, tested AI agent (system prompt, retrieval config, tools, output contract), writes its
own exam, improves the agent (at most 3 iterations), and ships it with an **honest report**.

> You are not looking at a chatbot. You are looking at the machine that builds the chatbot,
> tests it like a QA engineer, and ships it with evidence.

## Results (committed demos)

| Demo | Documents | Exam | Overall | Hidden* | Notes |
|---|---|---|---|---|---|
| `runs/ship_spares` | parts catalogue CSV + 2 supplier PDFs | 31 cases (incl. 3 code-computed calculations) | 90% | 100% | `csv_lookup` kept; `calculator` removed with evidence; 3 real failures reported |
| `runs/hr_policy` | 3 HR policy PDFs | 27 cases | 100% | 100% | guard turned 2 uncovered topics into refusals; 100% explained, not celebrated |

\*Hidden cases are never shown to the optimizer, so they give the honest score.
Start with each run's `REPORT.md`, or open it in the web UI.

## Screenshots

| Runs | Report |
|---|---|
| ![Runs page](docs/screenshots/runs.png) | ![Report page](docs/screenshots/report.png) |
| **Build** | **Chat** |
| ![Build page](docs/screenshots/build.png) | ![Chat page](docs/screenshots/chat.png) |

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
provenance, scope and budgets.

- **Retrieval:** hybrid search (BM25 written from scratch + `bge-small` embeddings, fused with
  reciprocal rank fusion). Chunks are built from whole facts, so every citation maps to facts.
- **Tool registry:** `csv_lookup`, `calculator` (safe, no `eval`), `weather` (keyless Open-Meteo),
  `current_date`. The generator proposes tools, code verifies them, ablation tests them.
- **Models (Groq, open-weight):** factory `openai/gpt-oss-120b`, agent `openai/gpt-oss-20b`,
  judge `qwen/qwen3.8-27b`, a **different family** from the agent, on purpose.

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
| 8 | Runnable generic chat runner | `forge chat` (CLI), `POST /runs/{name}/chat` (API) and the **Chat** page (UI) |
| 9 | Two full demonstrations | `runs/ship_spares`, `runs/hr_policy` (all artifacts committed); synthesis prompt in `prompts/demo_doc_writer.md` |

**Stretch goals:** budget enforcement: `--token-budget` (tokens) and `--time-budget`
(seconds) stop optimizing *before* a round would exceed them, and the loop stops early when
2 rounds in a row bring no improvement ("stopped paying for itself"); human checkpoint
(`forge run --approve`: review and edit the requirements before generation); Streamlit web
UI over a FastAPI backend, hosted on Streamlit Community Cloud.

Factory vs human baseline (`python -m forgeai.baseline`): a hand-written ship-spares agent on
the same exam and judge calibration ties the factory at 28/31, winning the factory's three
failures and losing three cases of its own; see `runs/ship_spares/BASELINE.md`.

## Quick start: see the demos in 2 minutes (no API key, no tokens)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,ui]"

python -m forgeai report runs\ship_spares data\demos\ship_spares\docs   # rebuild a report, no LLM calls
python -m streamlit run frontend/app.py                               # the UI (starts the API itself)
```
Open the **Runs** and **Report** pages to browse both demos. Building new agents and chatting
need a Groq key (below).

## Setup for building agents

```powershell
copy .env.example .env               # macOS/Linux: cp .env.example .env
```
Put your Groq key in `.env` (never commit it):
```
FORGEAI_LLM_PROVIDER=groq
FORGEAI_GROQ_API_KEY=your-key-here
```
A local Ollama profile is included in `.env.example`.

## Usage

```powershell
# Build an agent from a brief and documents
python -m forgeai run --docs data\demos\ship_spares\docs --brief-file data\demos\ship_spares\brief.txt --out runs\ship_spares

# Answer the intake questions yourself, and approve the requirements before generation
python -m forgeai run --docs <folder> --brief "<one paragraph>" --out runs\my_agent --interactive --approve

# Chat with a built agent
python -m forgeai chat runs\ship_spares data\demos\ship_spares\docs --ask "What does SP-1002 cost?" --trace

# Rebuild the report from a run's files (no LLM calls)
python -m forgeai report runs\ship_spares data\demos\ship_spares\docs

# Start the API (interactive docs at http://127.0.0.1:8000/docs)
python -m forgeai serve
```
`forge` is the same command as `python -m forgeai`. `forge run --help` lists all options
(`--overwrite`, `--max-iterations`, `--token-budget`, …).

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
python -m streamlit run frontend/app.py    # http://localhost:8501 (starts the API itself)
python -m forgeai serve                    # optional: run the API separately (docs at /docs)
```

| Page | What you can do |
|---|---|
| **Runs** | All agents as cards (score ring, status, failures); jump to a report or a chat; stage-by-stage tracker of any run |
| **Build** | Upload documents (PDF, CSV, Markdown, text) or pick a demo folder, write a brief, and watch the factory work live |
| **Report** | Score cards, scope, failure cards (expected vs agent), improvement timeline, tool verdicts, exam, warnings, prompt |
| **Chat** | Talk to any finished agent; example questions from its own exam; sources under every answer; refusals marked |

The UI contains **no factory logic**: every button calls the same tested API, so the web page
and the CLI always behave the same. It follows your light/dark setting (menu ⋮ → Settings →
Theme) and avoids pandas, which some locked-down Windows PCs block.

Hosted on Streamlit Community Cloud in single-process mode: when no API is running, the UI
starts it in a background thread (`frontend/embedded_api.py`).

## Project structure

```
forgeai/
├── src/forgeai/
│   ├── ledger/       documents → atomic facts with sources
│   ├── builder/      intake, groundability guard, agent generator
│   ├── exam/         blind exam writer + code-computed calculation cases
│   ├── audit/        deterministic rules, calibrated LLM judge, grading
│   ├── optimizer/    diagnosis, targeted patches with rollback, tool ablation
│   ├── passport/     the honest report, written by code
│   ├── runner/       generic chat runner for any agent definition
│   ├── core/         LLM clients + cache, retrieval, tools, schemas
│   ├── api/          FastAPI backend
│   ├── factory.py    the pipeline: stages, manifest, checkpoint
│   └── cli.py        forge run | chat | report | serve
├── frontend/         Streamlit UI (Runs, Build, Report, Chat)
├── prompts/          every LLM prompt, committed
├── data/demos/       demo briefs, documents and synthesis outputs
├── runs/             the two committed demo runs
├── scripts/          check_groq.py (budget check)
└── tests/            260 hermetic tests
```

## Cost and rate limits

One full run uses about **130–170K tokens**. Groq's free tier allows about 200K tokens per
model per day, so plan about **one full run per day per account**.

- Waits are printed (`Groq rate limit: waiting 7s…`).
- If the daily limit is reached, the run **stops with a clear message** instead of producing
  a misleading report. Finished LLM calls are cached in `.cache/`, so a re-run resumes cheaply.
- `python scripts\check_groq.py` checks whether a realistic call fits right now.

## Tests

```powershell
pytest            # 260 hermetic tests: no network, no API key needed
pytest -m live    # optional live tests against the configured provider
ruff check .
```

## Honesty notes

- **No outputs are hardcoded.** Every score in `runs/` comes from a real factory run.
- The HR demo scores 100%. On a 27-case auto-generated exam over short policy documents, that
  means "no failures found", not "flawless"; the passport says so automatically.
- A few grading rules were added after demo failures (number words, "out of stock" = 0). They
  are generic, but were tuned on these demos; this is stated in every report.
- The committed demos were produced just before two prompt-wording cleanups (neutral examples
  instead of demo column names). Re-running reproduces them with the new wording.

## Known limitations

- Facts come from rule-based sentence splitting; PDF headings are detected heuristically.
- Citations are chunk-level, so "cited facts" may include facts the answer did not use.
- Hidden sets are small (8–9 cases): one case moves the hidden score by about 11 points.
- Scores are estimates: the exam, the agent and the judge all use LLMs.
- A rule in a prompt is a request, not a guarantee (for example "list every matching record").
  Guarantees live in code.
- An accepted fix can get credit for cases that only flipped because a transient agent error
  did not repeat (seen in the ship demo's first iteration); the log shows exactly which cases
  changed, so this is visible, not hidden.

## Troubleshooting

| Problem | Fix |
|---|---|
| ForgeAI uses an old API key | Environment variables override `.env`: `Get-ChildItem Env:FORGEAI* \| Remove-Item`, then open a new terminal |
| `forge` is blocked or not found | Use `python -m forgeai …` instead |
| UI says "Backend not reachable" | Check the API URL in the sidebar; or start the API yourself with `python -m forgeai serve` |
| UI shows a white page | Stop every Streamlit process (`netstat -ano \| findstr :8501`), then start one again |
| A run stops with "daily token limit" | Wait (the budget refills gradually) and re-run; the cache replays finished work for free |

## Lessons learned

Running the factory on real data found bugs that unit tests could not:
measurement errors ("six" vs "6", "not in stock" vs 0) were as common as agent errors;
an LLM guard gave different verdicts on different days (now overruled by code); a native
tool call crashed answers (now repaired); silent rate-limit waits looked like hangs (now
announced and stopped); a rate-limit outage once produced a confident 0% report (now the run
stops when an evaluation is unusable). Each fix is pinned by a regression test with the real
failing input.
