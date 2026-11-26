# ForgeAI - The Agent That Builds Agents

ForgeAI takes a one-paragraph brief and a folder of documents, and autonomously
produces a working, tested AI agent with an honest quality report.

## Architecture: "Three Rooms and a Fact Ledger"

- **Fact Ledger** - every document is split into atomic facts with source IDs.
- **Builder Room** - interviews the requester, guards against ungroundable topics, builds the agent genome.
- **Exam Room** - writes blind, self-verified tests (practice set + hidden set).
- **Audit Room** - calibrated judge, evidence-based diagnosis, targeted patches with rollback.
- **Agent Passport** - the final agent plus honest evidence of its quality.

## Setup (Windows)

    python -m venv .venv
    .venv\Scripts\activate
    pip install -e ".[dev]"
    copy .env.example .env

## Run tests

    pytest -v