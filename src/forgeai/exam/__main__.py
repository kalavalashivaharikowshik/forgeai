"""Build the blind exam for an intake run.

Usage:
    python -m forgeai.exam runs/hr_policy data/demos/hr_policy/docs
"""

import argparse
import sys
from pathlib import Path

from forgeai.builder.models import GroundingReport
from forgeai.config import get_settings
from forgeai.core.llm import get_llm
from forgeai.core.retrieval import get_embedder
from forgeai.core.schemas import Requirements
from forgeai.exam import build_exam, save_exam
from forgeai.ledger import build_ledger_from_folder


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Generate the blind exam (evals.json).")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)

    settings = get_settings()
    requirements = Requirements.load(args.run_dir / "requirements.json")
    grounding = GroundingReport.load(args.run_dir / "grounding.json")
    ledger, _ = build_ledger_from_folder(args.folder)
    llm = get_llm(settings)

    result = build_exam(
        requirements, grounding, ledger, llm=llm, embedder=get_embedder(settings), settings=settings
    )
    report = result.report
    print(f"Exam for {requirements.agent_name}")
    print(f"  generated: {report.generated} | kept: {report.kept} | dropped: {len(report.dropped)}")
    print(f"  by category: {', '.join(f'{k} {v}' for k, v in report.by_category.items())}")
    print(f"  split: practice {report.practice} | hidden {report.hidden}")
    if report.dropped:
        print("\nDropped (tests that failed their own test):")
        for case in report.dropped:
            print(f"  - [{case.category}] {case.question}\n      -> {case.reason}")
    print("\nSample cases:")
    for case in result.eval_set.cases[:: max(1, len(result.eval_set.cases) // 6)]:
        detail = (
            "must refuse" if case.should_refuse else f"key points: {', '.join(case.key_points)}"
        )
        print(f"  {case.case_id} [{case.category.value}/{case.split.value}] {case.question}")
        print(f"      -> {detail} | facts: {', '.join(case.expected_fact_ids) or '-'}")
    for warning in report.warnings:
        print(f"\nWARNING: {warning}")

    save_exam(result, args.run_dir)
    print(f"\nLLM usage: calls={llm.usage.calls} tokens={llm.usage.total_tokens}")
    print(f"Saved evals.json and exam_report.json to {args.run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
