"""Run the exam against an agent, calibrate the judge, grade, and print the scorecard.

Usage:
    python -m forgeai.audit runs/hr_policy data/demos/hr_policy/docs
    python -m forgeai.audit runs/hr_policy data/demos/hr_policy/docs --agent agent_v1.json
"""

import argparse
import sys
from pathlib import Path

from forgeai.audit import CANARY_KINDS, evaluate_agent, save_evaluation
from forgeai.config import get_settings
from forgeai.core.llm import get_llm
from forgeai.core.retrieval import get_embedder
from forgeai.core.schemas import EvalSet
from forgeai.ledger import build_ledger_from_folder
from forgeai.runner import load_runner


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Evaluate an agent on its blind exam.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--agent", default="agent_v0.json")
    args = parser.parse_args(argv)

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
    genome = runner.genome
    print(f"Running {len(eval_set.cases)} cases against {genome.name} v{genome.version} ...")

    def progress(number, total, case, trace) -> None:
        status = "error" if trace.error else ("refused" if trace.refused else "answered")
        print(f"  [{number:>2}/{total}] {case.case_id} {status}")

    evaluation = evaluate_agent(
        runner, eval_set, ledger, llm=llm, settings=settings, progress=progress
    )
    calibration, card = evaluation.calibration, evaluation.scorecard

    print("\nJudge calibration (planted answers with known verdicts):")
    for kind in CANARY_KINDS:
        rows = [c for c in calibration.canaries if c.kind == kind]
        agreed = sum(c.judged_pass == c.expected_pass for c in rows)
        print(f"  {kind:<16} {agreed}/{len(rows)} agreed")
    verdict = "trusted" if calibration.trusted else "NOT trusted"
    print(f"  agreement: {calibration.agreement:.0%} -> {verdict}")

    print(f"\nScorecard v{card.agent_version}:")
    print(f"  overall:  {card.passed}/{card.total} = {card.score:.0%}")
    print(f"  practice: {pct(card.practice_score)} | hidden: {pct(card.hidden_score)}")
    categories = ", ".join(f"{k} {v.passed}/{v.total}" for k, v in card.by_category.items())
    print(f"  by category: {categories}")

    failures = [r for r in evaluation.results if not r.passed]
    if failures:
        print("\nFailures:")
        for result in failures:
            print(
                f"  {result.case_id} "
                f"[{result.category.value}/{result.split.value}] "
                f"({result.judged_by})"
            )
            for reason in result.reasons:
                print(f"      - {reason}")
    for warning in card.warnings:
        print(f"\nWARNING: {warning}")

    folder = save_evaluation(evaluation, args.run_dir)
    print(f"\nTokens: agent={card.agent_tokens} judge={card.judge_tokens}")
    print(f"Saved to {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
