"""Tool ablation: every attached tool must PROVE it earns its place.

Uses the tool calls already recorded in the final traces, so it only re-runs the
few practice cases that actually used a tool. Hidden cases never drive decisions.
"""

from pydantic import Field

from forgeai.audit import Evaluation
from forgeai.core.schemas import AgentGenome, EvalSet, EvalSplit, ForgeModel
from forgeai.optimizer.loop import Evaluator


class ToolAblation(ForgeModel):
    tool: str
    used_in_cases: list[str] = Field(default_factory=list)
    tested_cases: list[str] = Field(default_factory=list)
    passed_with: int | None = None
    passed_without: int | None = None
    kept: bool
    reason: str


class AblationReport(ForgeModel):
    results: list[ToolAblation] = Field(default_factory=list)
    final_version: int
    reevaluated: bool = False
    reverted: bool = False
    note: str = ""


def _without_tools(genome: AgentGenome, removed: set[str], version: int) -> AgentGenome:
    data = genome.model_dump()
    data["tools"] = [tool for tool in data["tools"] if tool["name"] not in removed]
    data["version"] = version
    return AgentGenome.model_validate(data)


def ablate_tools(
    genome: AgentGenome,
    eval_set: EvalSet,
    final_eval: Evaluation,
    *,
    evaluate: Evaluator,
    version: int,
) -> tuple[AgentGenome, AblationReport, Evaluation | None]:
    """Returns (agent to ship, report, new full evaluation or None if nothing changed)."""
    if not genome.tools:
        return genome, AblationReport(final_version=genome.version, note="no tools attached"), None

    cases = {case.case_id: case for case in eval_set.cases}
    passed = {result.case_id: result.passed for result in final_eval.results}
    used: dict[str, list[str]] = {tool.name.value: [] for tool in genome.tools}
    for case, trace in zip(eval_set.cases, final_eval.traces, strict=True):
        for call in trace.tool_calls:
            if call.tool in used and case.case_id not in used[call.tool]:
                used[call.tool].append(case.case_id)

    results: list[ToolAblation] = []
    removed: set[str] = set()
    for tool, case_ids in used.items():
        practice = [cid for cid in case_ids if cases[cid].split == EvalSplit.PRACTICE]
        if not case_ids:
            removed.add(tool)
            results.append(
                ToolAblation(
                    tool=tool,
                    kept=False,
                    reason="never called in the whole exam, so there is no evidence it is needed",
                )
            )
            continue
        if not practice:
            results.append(
                ToolAblation(
                    tool=tool,
                    used_in_cases=case_ids,
                    kept=True,
                    reason=(
                        "used only in hidden cases; kept, because hidden cases "
                        "never drive decisions"
                    ),
                )
            )
            continue

        trial = evaluate(
            _without_tools(genome, {tool}, version),
            EvalSet(cases=[cases[cid] for cid in practice]),
            final_eval.calibration,
        )
        with_tool = sum(passed[cid] for cid in practice)
        without_tool = sum(result.passed for result in trial.results)
        kept = without_tool < with_tool
        if not kept:
            removed.add(tool)
        verdict = "it earns its place" if kept else "it is not needed"
        results.append(
            ToolAblation(
                tool=tool,
                used_in_cases=case_ids,
                tested_cases=practice,
                passed_with=with_tool,
                passed_without=without_tool,
                kept=kept,
                reason=(
                    f"without it {without_tool}/{len(practice)} practice cases pass "
                    f"(with it: {with_tool}), so {verdict}"
                ),
            )
        )

    if not removed:
        return genome, AblationReport(results=results, final_version=genome.version), None

    candidate = _without_tools(genome, removed, version)
    evaluation = evaluate(candidate, eval_set, final_eval.calibration)  # full exam: honest scores
    before = final_eval.scorecard.practice_score or 0.0
    after = evaluation.scorecard.practice_score or 0.0
    if after < before:
        note = (
            f"removing {', '.join(sorted(removed))} lowered practice {before:.0%} -> "
            f"{after:.0%}, so the removal was reverted"
        )
        report = AblationReport(
            results=results,
            final_version=genome.version,
            reevaluated=True,
            reverted=True,
            note=note,
        )
        return genome, report, None
    report = AblationReport(
        results=results,
        final_version=candidate.version,
        reevaluated=True,
        note=f"removed {', '.join(sorted(removed))}",
    )
    return candidate, report, evaluation
