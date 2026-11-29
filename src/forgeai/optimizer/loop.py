"""The critic-optimizer loop.

Diagnose -> one targeted patch -> re-run practice -> keep or roll back.

Honesty rules built into the loop:
- The optimizer only ever sees PRACTICE failures.
- Hidden cases run only on v0 and on the final agent - never on intermediate versions.
- A patch is kept only if the practice score strictly improves; otherwise it is rolled back.
"""

import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from forgeai.audit import (
    Calibration,
    CaseResult,
    Evaluation,
    Progress,
    evaluate_agent,
    save_evaluation,
)
from forgeai.config import Settings
from forgeai.core.llm import LLMClient
from forgeai.core.retrieval import Embedder
from forgeai.core.schemas import AgentGenome, EvalCase, EvalSet, EvalSplit, FactLedger, Requirements
from forgeai.optimizer.diagnosis import diagnose, plan_fixes
from forgeai.optimizer.models import IterationLog, OptimizationLog
from forgeai.optimizer.patches import (
    PatchResult,
    critic_patch,
    hallucination_patch,
    prompt_defect_patch,
    retrieval_patch,
)
from forgeai.runner import AgentRunner, AgentTrace

Evaluator = Callable[[AgentGenome, EvalSet, Calibration | None], Evaluation]
Record = tuple[EvalCase, AgentTrace, CaseResult]


@dataclass
class OptimizationResult:
    best: AgentGenome
    log: OptimizationLog
    final: Evaluation


MAX_ERROR_SHARE = 0.5


class UnusableEvaluationError(RuntimeError):
    """Most answers are errors, so scores and decisions from this evaluation would be garbage."""


def check_usable(evaluation: Evaluation) -> Evaluation:
    errors = [trace.error for trace in evaluation.traces if trace.error]
    if evaluation.traces and len(errors) > MAX_ERROR_SHARE * len(evaluation.traces):
        raise UnusableEvaluationError(
            f"{len(errors)} of {len(evaluation.traces)} answers failed with errors, so this "
            f"evaluation cannot be trusted. First error: {errors[0][:300]}"
        )
    return evaluation


HIDDEN_NOISE_CASES = 1  # same idea as ablation: one case is noise, not a trend


def overfitting_warning(baseline: Evaluation, final: Evaluation) -> str | None:
    """Practice went up while hidden went DOWN by more than noise: the fixes may not generalise."""

    def passed(evaluation: Evaluation, split: EvalSplit) -> int:
        return sum(result.passed for result in evaluation.results if result.split == split)

    practice_before = passed(baseline, EvalSplit.PRACTICE)
    practice_after = passed(final, EvalSplit.PRACTICE)
    hidden_before = passed(baseline, EvalSplit.HIDDEN)
    hidden_after = passed(final, EvalSplit.HIDDEN)
    drop = hidden_before - hidden_after
    if practice_after > practice_before and drop > HIDDEN_NOISE_CASES:
        return (
            f"Practice improved ({practice_before} -> {practice_after} passing) but hidden dropped "
            f"by {drop} cases ({hidden_before} -> {hidden_after}): possible overfitting."
        )
    return None


def make_evaluator(
    ledger: FactLedger,
    docs_folder: Path,
    *,
    llm: LLMClient,
    embedder: Embedder,
    settings: Settings,
    progress: Progress | None = None,
) -> Evaluator:
    """The real evaluator: build a runner for a genome, then run and grade the cases."""

    def evaluate(
        genome: AgentGenome, eval_set: EvalSet, calibration: Calibration | None
    ) -> Evaluation:
        runner = AgentRunner(
            genome,
            ledger,
            llm=llm,
            embedder=embedder,
            model=settings.agent_model,
            docs_folder=docs_folder,
            max_retries=settings.llm_max_retries,
        )
        return evaluate_agent(
            runner,
            eval_set,
            ledger,
            llm=llm,
            settings=settings,
            calibration=calibration,
            progress=progress,
        )

    return lambda genome, eval_set, calibration: check_usable(
        evaluate(genome, eval_set, calibration)
    )


def _practice_records(cases: list[EvalCase], evaluation: Evaluation) -> dict[str, Record]:
    return {
        case.case_id: (case, trace, result)
        for case, trace, result in zip(cases, evaluation.traces, evaluation.results, strict=True)
        if case.split == EvalSplit.PRACTICE
    }


def compare_results(
    before: list[CaseResult], after: list[CaseResult]
) -> tuple[list[str], list[str]]:
    """Which cases a patch fixed, and which it broke (regressions)."""
    previous = {result.case_id: result.passed for result in before}
    fixed = [r.case_id for r in after if r.passed and not previous.get(r.case_id, False)]
    broken = [r.case_id for r in after if not r.passed and previous.get(r.case_id, False)]
    return fixed, broken


def _propose(
    category: str,
    genome: AgentGenome,
    diagnoses,
    records: dict[str, Record],
    requirements: Requirements,
    llm: LLMClient,
    settings: Settings,
    version: int,
) -> PatchResult:
    if category == "retrieval_miss":
        return retrieval_patch(genome, diagnoses, version)
    if category == "hallucination":
        return hallucination_patch(genome, diagnoses, version)
    if category == "prompt_defect":
        return prompt_defect_patch(genome, diagnoses, version)
    if category == "wrong_refusal":
        return critic_patch(
            genome,
            diagnoses,
            {case_id: record[0] for case_id, record in records.items()},
            {case_id: record[1] for case_id, record in records.items()},
            requirements,
            llm=llm,
            model=settings.factory_model,
            version=version,
            max_retries=settings.llm_max_retries,
        )
    return None


def optimize(
    genome: AgentGenome,
    eval_set: EvalSet,
    requirements: Requirements,
    *,
    evaluate: Evaluator,
    llm: LLMClient,
    settings: Settings,
    run_dir: Path | None = None,
    progress: Callable[[str], None] | None = None,
    token_budget: int | None = None,
    time_budget_s: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> OptimizationResult:

    start_tokens, start_time = llm.usage.total_tokens, clock()
    say = progress or (lambda message: None)
    practice_set = EvalSet(cases=eval_set.practice)
    patience = settings.optimizer_patience
    if time_budget_s is None:
        time_budget_s = settings.run_time_budget_s

    # Baseline: the FULL exam (practice + hidden), calibrating the judge once
    say(f"Evaluating v{genome.version} on the full exam ({len(eval_set.cases)} cases)")
    baseline_start = clock()
    baseline = evaluate(genome, eval_set, None)

    calibration = baseline.calibration
    if run_dir:
        save_evaluation(baseline, run_dir, name=f"eval_v{genome.version}")

    share = len(practice_set.cases) / max(1, len(eval_set.cases))
    iteration_seconds = (clock() - baseline_start) * share
    best_genome = genome
    best = _practice_records(eval_set.cases, baseline)
    best_score = baseline.scorecard.practice_score or 0.0
    base_card = baseline.scorecard
    per_case = (base_card.agent_tokens + base_card.judge_tokens) / max(1, base_card.total)
    iteration_cost = int(per_case * len(practice_set.cases))
    say(f"v{genome.version} practice score: {best_score:.0%}")

    iterations: list[IterationLog] = []
    exhausted: set[str] = set()
    stop_reason = f"reached the maximum of {settings.max_iterations} iterations"
    unpaid = 0

    for iteration in range(1, settings.max_iterations + 1):
        diagnoses = [
            d for case, trace, result in best.values() if (d := diagnose(case, trace, result))
        ]
        counts = dict(Counter(d.category for d in diagnoses))
        if not diagnoses:
            stop_reason = "no practice failures left"
            break
        if unpaid >= patience:
            stop_reason = (
                f"stopped paying for itself: {unpaid} iterations in a row brought no improvement"
            )
            break
        elapsed = clock() - start_time
        if time_budget_s is not None and elapsed + iteration_seconds > time_budget_s:
            stop_reason = (
                f"time budget: the next iteration (~{iteration_seconds:.0f}s) would exceed "
                f"the budget of {time_budget_s:.0f}s (elapsed {elapsed:.0f}s)"
            )
            break
        spent = llm.usage.total_tokens - start_tokens
        if token_budget is not None and spent + iteration_cost > token_budget:
            stop_reason = (
                f"token budget: the next iteration (~{iteration_cost} tokens) would exceed "
                f"the budget of {token_budget} (spent {spent})"
            )
            break

        proposal, chosen = None, ""
        for category in plan_fixes(diagnoses):
            if category in exhausted:
                continue
            proposal = _propose(
                category, best_genome, diagnoses, best, requirements, llm, settings, iteration
            )
            if proposal is not None:
                chosen = category
                break
            exhausted.add(category)
        if proposal is None:
            stop_reason = "no targeted fix left to try"
            break

        candidate, patch = proposal
        say(
            f"Iteration {iteration}: {chosen} -> patch {patch.target} "
            f"({len(patch.addressed_cases)} cases)"
        )
        round_start, tokens_before = clock(), llm.usage.total_tokens
        evaluation = evaluate(candidate, practice_set, calibration)  # practice ONLY
        iteration_seconds = clock() - round_start  # real cost of a round: better estimates
        if (used := llm.usage.total_tokens - tokens_before) > 0:
            iteration_cost = used
        score = evaluation.scorecard.practice_score or 0.0
        records = _practice_records(practice_set.cases, evaluation)
        fixed, broken = compare_results(
            [record[2] for record in best.values()], [record[2] for record in records.values()]
        )
        accepted = score > best_score
        iterations.append(
            IterationLog(
                iteration=iteration,
                candidate_version=candidate.version,
                failure_counts=counts,
                patch=patch,
                practice_before=best_score,
                practice_after=score,
                accepted=accepted,
                fixed_cases=fixed,
                broken_cases=broken,
                note="accepted" if accepted else "rolled back: practice score did not improve",
            )
        )
        if run_dir:
            candidate.save(run_dir / f"agent_v{candidate.version}.json")
            save_evaluation(evaluation, run_dir, name=f"eval_v{candidate.version}")
        say(
            f"  practice {best_score:.0%} -> {score:.0%}: "
            f"{'ACCEPTED' if accepted else 'ROLLED BACK'}"
        )
        if accepted:
            best_genome, best, best_score = candidate, records, score
            unpaid = 0
        else:
            exhausted.add(chosen)
            unpaid += 1

    # Final: the best agent on the FULL exam (the first time hidden cases see a changed agent)
    if best_genome is genome:
        final = baseline
    else:
        say(f"Evaluating best agent v{best_genome.version} on the full exam")
        final = evaluate(best_genome, eval_set, calibration)
        if run_dir:
            save_evaluation(final, run_dir, name="eval_final")

    warnings = []
    before, after = baseline.scorecard, final.scorecard
    if warning := overfitting_warning(baseline, final):
        warnings.append(warning)

    log = OptimizationLog(
        baseline=before,
        final=after,
        final_version=best_genome.version,
        iterations=iterations,
        stop_reason=stop_reason,
        warnings=warnings,
    )
    if run_dir:
        log.save(run_dir / "iteration_log.json")
        best_genome.save(run_dir / "agent_final.json")
    return OptimizationResult(best=best_genome, log=log, final=final)
