"""Grade a hand-written agent on a run's exam and compare it with the factory's final agent.

Usage:
    python -m forgeai.baseline runs/ship_spares data/demos/ship_spares/docs --agent agent_human.json

Results go to <run>/eval_human/ and <run>/BASELINE.md; the factory's files are never touched.
"""

import argparse
import json
import sys
from pathlib import Path

from forgeai.audit import Calibration, evaluate_agent, save_evaluation
from forgeai.baseline.compare import compare_outcomes, load_results, render_baseline_report
from forgeai.config import get_settings
from forgeai.core.llm import get_llm
from forgeai.core.retrieval import get_embedder
from forgeai.core.schemas import EvalSet
from forgeai.ledger import build_ledger_from_folder
from forgeai.runner import load_runner


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Factory vs human baseline on the same exam.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--agent", default="agent_human.json")
    args = parser.parse_args(argv)

    final_dir = args.run_dir / "eval_final"
    if not final_dir.exists():
        final_dir = args.run_dir / "eval_v0"  # the factory kept its first agent

    settings = get_settings()
    llm = get_llm(settings)
    runner = load_runner(
        args.run_dir / args.agent,
        args.folder,
        settings=settings,
        llm=llm,
        embedder=get_embedder(settings),
    )
    eval_set = EvalSet.load(args.run_dir / "evals.json")
    ledger, _ = build_ledger_from_folder(args.folder)
    calibration = Calibration.model_validate_json(
        (final_dir / "calibration.json").read_text(encoding="utf-8")
    )  # the factory's judge calibration: same judge, fair comparison, fewer tokens
    print(f"Grading {runner.genome.name} on {len(eval_set.cases)} cases (factory exam) ...")

    def progress(number, total, case, trace) -> None:
        status = "error" if trace.error else ("refused" if trace.refused else "answered")
        print(f"  [{number:>2}/{total}] {case.case_id} {status}")

    evaluation = evaluate_agent(
        runner,
        eval_set,
        ledger,
        llm=llm,
        settings=settings,
        calibration=calibration,
        progress=progress,
    )
    save_evaluation(evaluation, args.run_dir, name="eval_human")

    factory_rows = load_results(final_dir / "results.json")
    groups = compare_outcomes(
        {row["case_id"]: bool(row["passed"]) for row in factory_rows},
        {result.case_id: result.passed for result in evaluation.results},
    )
    report = render_baseline_report(
        factory_card=json.loads((final_dir / "scorecard.json").read_text(encoding="utf-8")),
        human_card=evaluation.scorecard.model_dump(mode="json"),
        groups=groups,
        questions={case.case_id: case.question for case in eval_set.cases},
        reasons={
            "factory": {row["case_id"]: row.get("reasons", []) for row in factory_rows},
            "human": {result.case_id: list(result.reasons) for result in evaluation.results},
        },
    )
    (args.run_dir / "BASELINE.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Tokens used: {llm.usage.total_tokens}. Saved eval_human/ and BASELINE.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
