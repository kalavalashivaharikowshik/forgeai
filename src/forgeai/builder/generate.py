"""Generate the agent genome from a finished intake run.

Usage:
    python -m forgeai.builder.generate runs/try_intake data/samples/hr_mini
"""

import argparse
import sys
from pathlib import Path

from forgeai.builder.generator import generate_agent, save_generation
from forgeai.builder.models import GroundingReport
from forgeai.config import get_settings
from forgeai.core.llm import get_llm
from forgeai.core.schemas import Requirements
from forgeai.ledger import build_ledger_from_folder


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Generate agent_v0.json from an intake run.")
    parser.add_argument(
        "run_dir", type=Path, help="Folder with requirements.json and grounding.json"
    )
    parser.add_argument("folder", type=Path, help="Document folder")
    args = parser.parse_args(argv)

    settings = get_settings()
    requirements = Requirements.load(args.run_dir / "requirements.json")
    grounding = GroundingReport.load(args.run_dir / "grounding.json")
    ledger, _ = build_ledger_from_folder(args.folder)
    llm = get_llm(settings)

    result = generate_agent(
        requirements, grounding, ledger, args.folder, llm=llm, settings=settings
    )
    genome = result.genome

    print(f"Agent: {genome.name} (v{genome.version})")
    print("\nTool decisions:")
    for decision in result.report.tool_decisions or []:
        mark = "ACCEPT" if decision.accepted else "REJECT"
        print(f"  [{mark}] {decision.tool} for '{decision.topic}' -- {decision.reason}")
    if not result.report.tool_decisions:
        print("  (no tools proposed)")
    print(f"  attached: {', '.join(t.value for t in genome.tool_names) or 'none'}")

    r = genome.retrieval
    print(
        f"\nRetrieval: chunk_size={r.chunk_size} overlap={r.chunk_overlap} "
        f"top_k={r.top_k} mode={r.search_mode}"
    )
    print(f"\nSystem prompt ({result.report.system_prompt_words} words):\n")
    print(genome.render_system_prompt())

    if result.report.warnings:
        print("\nWarnings:")
        for warning in result.report.warnings:
            print(f"  - {warning}")

    save_generation(result, args.run_dir)
    print(f"\nLLM usage: calls={llm.usage.calls} tokens={llm.usage.total_tokens}")
    print(f"Saved agent_v0.json and generation_report.json to {args.run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
