"""Manual run of the intake stage.

Usage:
    python -m forgeai.builder data/samples/hr_mini --brief "..." --unattended --out runs/try_intake
    python -m forgeai.builder data/samples/hr_mini --brief "..."          (you answer the questions)
"""

import argparse
import sys
from pathlib import Path

from forgeai.builder import (
    ConsoleRequester,
    IntakeResult,
    StandInRequester,
    run_intake,
    save_intake,
)
from forgeai.config import get_settings
from forgeai.core.llm import get_llm
from forgeai.core.retrieval import get_embedder
from forgeai.ledger import build_ledger_from_folder


def print_summary(result: IntakeResult, mode: str) -> None:
    print(f"\nInterview ({len(result.transcript)} questions, mode={mode}):")
    for number, qa in enumerate(result.transcript, start=1):
        tag = "  [assumed]" if qa.assumed else ""
        print(f"  Q{number} {qa.question}\n     A: {qa.answer}{tag}")

    req = result.requirements
    print(f"\nRequirements: {req.agent_name}")
    print(f"  scope:    {req.scope}")
    print(f"  audience: {req.audience} | tone: {req.tone}")
    print(f"  must answer: {', '.join(req.must_answer_topics)}")
    print(f"  must refuse: {', '.join(req.must_refuse_topics) or '-'}")

    print("\nGroundability:")
    for topic in result.grounding.topics:
        if topic.supported:
            print(f"  [OK]   {topic.topic}  <- {', '.join(topic.fact_ids)}")
        else:
            print(f"  [GAP]  {topic.topic}  -- {topic.reason}")
    for doc in result.grounding.uncovered_documents:
        print(f"  [WARN] {doc} is not used by any must-answer topic")

    if req.assumptions:
        print("\nAssumptions and scope decisions:")
        for assumption in req.assumptions:
            print(f"  - {assumption}")
    print(f"\nAssumptions: {len(req.assumptions)} | Gaps: {len(req.gaps)}")


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")  # never crash on unusual characters from the LLM
    parser = argparse.ArgumentParser(description="Run the ForgeAI intake stage.")
    parser.add_argument("folder", type=Path, help="Document folder")
    parser.add_argument("--brief", required=True, help="One-paragraph brief")
    parser.add_argument("--unattended", action="store_true", help="Stand-in answers the questions")
    parser.add_argument("--out", type=Path, default=None, help="Folder to save the artifacts")
    args = parser.parse_args(argv)

    settings = get_settings()
    ledger, _ = build_ledger_from_folder(args.folder)
    llm = get_llm(settings)
    requester = StandInRequester() if args.unattended else ConsoleRequester()
    mode = "unattended" if args.unattended else "interactive"

    result = run_intake(
        args.brief,
        ledger,
        llm=llm,
        embedder=get_embedder(settings),
        requester=requester,
        settings=settings,
    )
    print_summary(result, mode)
    print(f"LLM usage: calls={llm.usage.calls} tokens={llm.usage.total_tokens}")
    if args.out:
        save_intake(result, args.out)
        print(f"Saved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
