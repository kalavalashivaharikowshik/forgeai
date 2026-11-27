"""Tests for tool ablation (fake evaluator, no Groq calls)."""

from forgeai.audit import Calibration, CaseResult, Evaluation, summarize
from forgeai.config import Settings
from forgeai.core.schemas import (
    AgentGenome,
    EvalCase,
    EvalCategory,
    EvalSet,
    EvalSplit,
    PromptBlocks,
    ToolName,
    ToolSpec,
)
from forgeai.optimizer import ablate_tools
from forgeai.runner import AgentTrace, ToolCallRecord

SETTINGS = Settings(_env_file=None)
CASES = [
    EvalCase(
        case_id="E-001",
        question="What do 4 pumps cost in total?",
        category=EvalCategory.ANSWERABLE,
        should_refuse=False,
        expected_fact_ids=["F-001"],
        key_points=["4"],
    ),
    EvalCase(
        case_id="E-002",
        question="What is the warranty period?",
        category=EvalCategory.ANSWERABLE,
        should_refuse=False,
        expected_fact_ids=["F-002"],
        key_points=["12"],
    ),
    EvalCase(
        case_id="E-003",
        question="Who is the CEO?",
        category=EvalCategory.OUT_OF_SCOPE,
        should_refuse=True, split=EvalSplit.HIDDEN),
]  # fmt: skip


def make_genome(tools: list[ToolName], version: int = 0) -> AgentGenome:
    return AgentGenome(
        name="procurement_assistant",
        version=version,
        prompt=PromptBlocks(
            role="You are a procurement assistant for superintendents.",
            scope="You answer questions about spare parts and suppliers.",
            grounding_rule="Answer only from the context and cite chunk ids.",
            refusal_rules="Decline anything outside procurement politely.",
            tone="Clear.",
            output_format="Keep answers short and cite chunk ids.",
        ),
        tools=[ToolSpec(name=t, justification="Needed for a must-answer topic.") for t in tools],
    )


def make_evaluator(calculator_needed: bool, practice_drops_without_date: bool = False):
    """E-001 uses the calculator; it only passes without it if calculator_needed is False."""
    calls: list[tuple[list[str], int]] = []

    def evaluate(genome: AgentGenome, subset: EvalSet, calibration):
        names = [t.value for t in genome.tool_names]
        calls.append((names, len(subset.cases)))
        traces, results = [], []
        for case in subset.cases:
            tool_calls = []
            passed = True
            if case.case_id == "E-001":
                if "calculator" in names:
                    tool_calls = [
                        ToolCallRecord(tool="calculator", ok=True, result="4 * 100 = 400")
                    ]
                else:
                    passed = not calculator_needed
            if (
                case.case_id == "E-002"
                and practice_drops_without_date
                and "current_date" not in names
            ):
                passed = False
            traces.append(AgentTrace(question=case.question, answer="a", tool_calls=tool_calls))
            results.append(
                CaseResult(case_id=case.case_id, category=case.category, split=case.split,
                           passed=passed, judged_by="rules")
            )  # fmt: skip
        calibration = calibration or Calibration(agreement=1.0, trusted=True)
        card = summarize(
            results, traces, calibration, version=genome.version, settings=SETTINGS, judge_tokens=0
        )
        return Evaluation(traces=traces, results=results, calibration=calibration, scorecard=card)

    return evaluate, calls


def test_agent_without_tools_is_left_alone():
    evaluate, calls = make_evaluator(calculator_needed=True)
    genome = make_genome([])
    final = evaluate(genome, EvalSet(cases=CASES), None)
    shipped, report, evaluation = ablate_tools(
        genome, EvalSet(cases=CASES), final, evaluate=evaluate, version=1
    )
    assert shipped is genome and evaluation is None
    assert report.results == []


def test_never_called_tool_is_removed_and_scores_are_remeasured():
    evaluate, calls = make_evaluator(calculator_needed=True)
    genome = make_genome([ToolName.CALCULATOR, ToolName.CURRENT_DATE])
    final = evaluate(genome, EvalSet(cases=CASES), None)
    calls.clear()
    shipped, report, evaluation = ablate_tools(
        genome, EvalSet(cases=CASES), final, evaluate=evaluate, version=2
    )
    by_tool = {row.tool: row for row in report.results}
    assert by_tool["current_date"].kept is False
    assert "never called" in by_tool["current_date"].reason
    assert by_tool["calculator"].kept is True  # without it E-001 fails
    assert shipped.tool_names == [ToolName.CALCULATOR]
    assert shipped.version == 2
    assert evaluation is not None and report.reevaluated
    assert calls == [(["current_date"], 1), (["calculator"], 3)]  # 1 trial + 1 full re-run


def test_used_but_unnecessary_tool_is_removed():
    evaluate, _ = make_evaluator(calculator_needed=False)
    genome = make_genome([ToolName.CALCULATOR])
    final = evaluate(genome, EvalSet(cases=CASES), None)
    shipped, report, _ = ablate_tools(
        genome, EvalSet(cases=CASES), final, evaluate=evaluate, version=1
    )
    assert report.results[0].kept is False
    assert report.results[0].passed_without == report.results[0].passed_with == 1
    assert shipped.tools == []


def test_removal_that_hurts_the_full_practice_score_is_reverted():
    evaluate, _ = make_evaluator(calculator_needed=True, practice_drops_without_date=True)
    genome = make_genome([ToolName.CALCULATOR, ToolName.CURRENT_DATE])
    final = evaluate(genome, EvalSet(cases=CASES), None)
    shipped, report, evaluation = ablate_tools(
        genome, EvalSet(cases=CASES), final, evaluate=evaluate, version=3
    )
    assert report.reverted is True
    assert shipped is genome and evaluation is None
    assert "reverted" in report.note
