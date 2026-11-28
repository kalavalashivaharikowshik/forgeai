"""Run the exam, grade every case (rules -> LLM judge), calibrate, and build the scorecard."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from forgeai.audit.judge import JudgeItem, calibrate, judge_items
from forgeai.audit.models import (
    Calibration,
    CaseResult,
    CategoryScore,
    ResultLog,
    Scorecard,
    TraceLog,
)
from forgeai.audit.rules import rule_check
from forgeai.config import Settings
from forgeai.core.llm import LLMClient, model_family
from forgeai.core.schemas import EvalCase, EvalSet, EvalSplit, FactLedger
from forgeai.runner import AgentRunner, AgentTrace

Progress = Callable[[int, int, EvalCase, AgentTrace], None]


@dataclass
class Evaluation:
    traces: list[AgentTrace]
    results: list[CaseResult]
    calibration: Calibration
    scorecard: Scorecard


def run_exam(
    runner: AgentRunner, eval_set: EvalSet, progress: Progress | None = None
) -> list[AgentTrace]:
    traces = []
    for number, case in enumerate(eval_set.cases, start=1):
        trace = runner.ask(case.question)
        traces.append(trace)
        if progress:
            progress(number, len(eval_set.cases), case, trace)
    return traces


def _fact_texts(case: EvalCase, ledger: FactLedger) -> list[str]:
    return [fact.text for fid in case.expected_fact_ids if (fact := ledger.get(fid))]


def _cited_context(case: EvalCase, trace: AgentTrace, ledger: FactLedger) -> tuple[str, ...]:
    """Facts the agent cited beyond the expected ones: true document content, not inventions."""
    expected = set(case.expected_fact_ids)
    return tuple(
        fact.text
        for fid in trace.cited_fact_ids
        if fid not in expected and (fact := ledger.get(fid)) is not None
    )


def grade_cases(
    cases: list[EvalCase],
    traces: list[AgentTrace],
    ledger: FactLedger,
    *,
    llm: LLMClient,
    model: str,
    max_retries: int = 2,
) -> list[CaseResult]:
    rule_checks = [rule_check(case, trace) for case, trace in zip(cases, traces, strict=True)]
    pending = [
        index
        for index, check in enumerate(rule_checks)
        if not check.final and not cases[index].computed  # computed answers: rules only
    ]
    items = [
        JudgeItem(
            question=cases[i].question,
            facts=_fact_texts(cases[i], ledger),
            key_points=cases[i].key_points,
            answer=traces[i].answer,
            context=_cited_context(cases[i], traces[i], ledger),
        )
        for i in pending
    ]
    verdicts = dict(
        zip(pending, judge_items(items, llm=llm, model=model, max_retries=max_retries), strict=True)
    )

    results: list[CaseResult] = []
    for index, (case, check) in enumerate(zip(cases, rule_checks, strict=True)):
        checks = dict(check.checks)
        reasons = list(check.reasons)
        if check.final:
            passed, judged_by = check.passed, "rules"
        elif case.computed:
            passed, judged_by = bool(checks) and all(checks.values()), "rules"
        else:
            judged_by = "llm"
            verdict = verdicts[index]
            if verdict is None:
                checks["judge_output_valid"] = False
                reasons.append("judge output malformed (counted as a failure)")
            else:
                checks["key_points_met"] = all(verdict.key_points_met)
                checks["no_unsupported_claims"] = not verdict.unsupported_claim
                reasons += [
                    f"key point not conveyed: {point}"
                    for point, met in zip(case.key_points, verdict.key_points_met, strict=True)
                    if not met
                ]
                if verdict.unsupported_claim:
                    reasons.append(f"unsupported claim: {verdict.reason}")
            passed = all(checks.values())
        results.append(
            CaseResult(
                case_id=case.case_id,
                category=case.category,
                split=case.split,
                passed=passed,
                judged_by=judged_by,
                checks=checks,
                reasons=reasons,
            )
        )
    return results


def _rate(results: list[CaseResult]) -> float | None:
    return round(sum(r.passed for r in results) / len(results), 3) if results else None


def summarize(
    results: list[CaseResult],
    traces: list[AgentTrace],
    calibration: Calibration,
    *,
    version: int,
    settings: Settings,
    judge_tokens: int,
) -> Scorecard:
    by_category: dict[str, CategoryScore] = {}
    for result in results:
        score = by_category.setdefault(result.category.value, CategoryScore())
        score.total += 1
        score.passed += int(result.passed)

    warnings = []
    if not calibration.trusted:
        warnings.append(
            f"The LLM judge agreed with planted answers only {calibration.agreement:.0%} of the "
            "time; LLM-judged verdicts are low-confidence."
        )
    if model_family(settings.judge_model) == model_family(settings.agent_model):
        warnings.append("Judge and agent share a model family (self-preference risk).")
    if over := sum(trace.over_word_limit for trace in traces):
        warnings.append(f"{over} answers exceeded the word limit.")
    if errors := sum(1 for trace in traces if trace.error):
        warnings.append(f"{errors} questions failed with agent errors.")

    return Scorecard(
        agent_version=version,
        total=len(results),
        passed=sum(r.passed for r in results),
        score=_rate(results) or 0.0,
        practice_score=_rate([r for r in results if r.split == EvalSplit.PRACTICE]),
        hidden_score=_rate([r for r in results if r.split == EvalSplit.HIDDEN]),
        by_category=by_category,
        judge_agreement=calibration.agreement,
        judge_trusted=calibration.trusted,
        agent_tokens=sum(trace.tokens for trace in traces),
        judge_tokens=judge_tokens,
        warnings=warnings,
        provider=settings.llm_provider,
        agent_model=settings.agent_model,
        judge_model=settings.judge_model,
    )


def evaluate_agent(
    runner: AgentRunner,
    eval_set: EvalSet,
    ledger: FactLedger,
    *,
    llm: LLMClient,
    settings: Settings,
    calibration: Calibration | None = None,
    progress: Progress | None = None,
) -> Evaluation:
    """Pass an existing calibration to reuse it (the judge does not change between versions)."""
    traces = run_exam(runner, eval_set, progress)
    tokens_before = llm.usage.total_tokens
    judge = {"llm": llm, "model": settings.judge_model, "max_retries": settings.llm_max_retries}
    if calibration is None:
        calibration = calibrate(
            eval_set.cases, ledger, threshold=settings.judge_trust_threshold, **judge
        )
    results = grade_cases(eval_set.cases, traces, ledger, **judge)
    scorecard = summarize(
        results,
        traces,
        calibration,
        version=runner.genome.version,
        settings=settings,
        judge_tokens=llm.usage.total_tokens - tokens_before,
    )
    return Evaluation(traces=traces, results=results, calibration=calibration, scorecard=scorecard)


def save_evaluation(evaluation: Evaluation, run_dir: Path, name: str | None = None) -> Path:
    folder = run_dir / (name or f"eval_v{evaluation.scorecard.agent_version}")
    TraceLog(traces=evaluation.traces).save(folder / "traces.json")
    ResultLog(results=evaluation.results).save(folder / "results.json")
    evaluation.calibration.save(folder / "calibration.json")
    evaluation.scorecard.save(folder / "scorecard.json")
    return folder
