"""Run the critic-optimizer loop on a run folder.

Usage:
    python -m forgeai.optimizer runs/hr_policy data/demos/hr_policy/docs
"""

import argparse
import sys
from pathlib import Path

from forgeai.config import get_settings
from forgeai.core.llm import get_llm
from forgeai.core.retrieval import get_embedder
from forgeai.core.schemas import AgentGenome, EvalSet, Requirements
from forgeai.ledger import build_ledger_from_folder
from forgeai.optimizer import make_evaluator, optimize


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Optimize an agent with targeted, logged patches.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--agent", default="agent_v0.json")
    args = parser.parse_args(argv)

    settings = get_settings()
    llm = get_llm(settings)
    genome = AgentGenome.load(args.run_dir / args.agent)
    eval_set = EvalSet.load(args.run_dir / "evals.json")
    requirements = Requirements.load(args.run_dir / "requirements.json")
    ledger, _ = build_ledger_from_folder(args.folder)

    def case_progress(number, total, case, trace) -> None:
        print(f"\r    case {number}/{total}", end="\n" if number == total else "", flush=True)

    evaluate = make_evaluator(
        ledger,
        args.folder,
        llm=llm,
        embedder=get_embedder(settings),
        settings=settings,
        progress=case_progress,
    )
    result = optimize(
        genome, eval_set, requirements, evaluate=evaluate, llm=llm, settings=settings,
        run_dir=args.run_dir, progress=print,
    )  # fmt: skip
    log = result.log

    print("\nIteration log:")
    for it in log.iterations:
        decision = "ACCEPTED" if it.accepted else "rolled back"
        print(
            f"  #{it.iteration} {it.patch.target:<24} practice {pct(it.practice_before)} -> "
            f"{pct(it.practice_after)}  {decision}"
        )
        print(f"      failures: {it.failure_counts}")
        print(
            f"      fixed: {', '.join(it.fixed_cases) or '-'} | "
            f"broke: {', '.join(it.broken_cases) or '-'}"
        )
    print(f"\nStop reason: {log.stop_reason}")
    print(f"Final agent: v{log.final_version}")
    print(f"  practice: {pct(log.baseline.practice_score)} -> {pct(log.final.practice_score)}")
    print(
        f"  hidden (never seen by the optimizer): {pct(log.baseline.hidden_score)} -> "
        f"{pct(log.final.hidden_score)}"
    )
    print(f"  overall: {pct(log.baseline.score)} -> {pct(log.final.score)}")
    for warning in log.warnings:
        print(f"\nWARNING: {warning}")
    print(f"\nLLM usage: calls={llm.usage.calls} tokens={llm.usage.total_tokens}")
    print(f"Saved iteration_log.json, agent_final.json and eval folders to {args.run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
