"""Chat with any generated agent.

Usage:
    python -m forgeai.runner runs/try_intake/agent_v0.json data/samples/hr_mini
    python -m forgeai.runner runs/try_intake/agent_v0.json data/samples/hr_mini \\
        --ask "How many sick days?" --trace
    add --trace to see retrieval, tool calls, citations and cost
"""

import argparse
import sys
from pathlib import Path

from forgeai.config import get_settings
from forgeai.core.llm import get_llm
from forgeai.core.retrieval import get_embedder
from forgeai.passport import Passport
from forgeai.runner import AgentRunner, AgentTrace, load_runner


def show(trace: AgentTrace, runner: AgentRunner, with_trace: bool) -> None:
    if trace.error:
        print(f"\n[error] {trace.error}")
        return
    tag = " [refused]" if trace.refused else ""
    print(f"\nAgent{tag}: {trace.answer}")
    if trace.citations:
        print(f"  sources: {'; '.join(runner.describe_source(c) for c in trace.citations)}")
    if with_trace:
        print(f"  retrieved chunks: {', '.join(trace.retrieved_chunk_ids) or '-'}")
        print(f"  retrieved facts:  {', '.join(trace.retrieved_fact_ids) or '-'}")
        print(f"  cited facts:      {', '.join(trace.cited_fact_ids) or '-'}")
        for call in trace.tool_calls:
            print(f"  tool: {call.tool}({call.args}) -> {call.result}")
        if trace.invalid_citations:
            print(f"  INVALID citations (never shown): {', '.join(trace.invalid_citations)}")
        if trace.over_word_limit:
            print("  WARNING: answer is over the word limit")
        print(f"  cost: tokens={trace.tokens} time={trace.latency_s:.2f}s")


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Chat with a generated ForgeAI agent.")
    parser.add_argument("agent", type=Path, help="Path to an agent_*.json file")
    parser.add_argument("folder", type=Path, help="Document folder the agent was built for")
    parser.add_argument("--ask", default=None, help="Ask one question and exit")
    parser.add_argument("--trace", action="store_true", help="Show retrieval, tools and cost")
    args = parser.parse_args(argv)

    settings = get_settings()
    runner = load_runner(
        args.agent,
        args.folder,
        settings=settings,
        llm=get_llm(settings),
        embedder=get_embedder(settings),
    )
    genome = runner.genome
    tools = ", ".join(t.value for t in genome.tool_names) or "none"
    print(
        f"Loaded {genome.name} v{genome.version} | model={settings.agent_model} "
        f"| tools: {tools} | chunks: {len(runner.retriever.chunks)}"
    )

    passport_file = args.agent.parent / "passport.json"
    if passport_file.exists():
        passport = Passport.load(passport_file)
        print(f"Passport: {passport.headline}")
        if passport.gaps:
            print(f"Known gaps (it will refuse these): {', '.join(g.topic for g in passport.gaps)}")

    if args.ask:
        show(runner.ask(args.ask), runner, args.trace)
        return 0

    print("Type a question, or 'exit' to quit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            show(runner.ask(question), runner, args.trace)
    return 0


if __name__ == "__main__":
    sys.exit(main())
