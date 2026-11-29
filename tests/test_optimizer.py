"""Tests for the critic-optimizer loop (fake evaluator + FakeLLM, no Groq calls)."""

import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from forgeai.audit import Calibration, CaseResult, Evaluation, summarize
from forgeai.config import Settings
from forgeai.core.llm import FakeLLM
from forgeai.core.schemas import (
    AgentGenome,
    EvalCase,
    EvalCategory,
    EvalSet,
    EvalSplit,
    PromptBlocks,
    Requirements,
    RetrievalConfig,
)
from forgeai.optimizer import (
    PRECISION,
    STRICT_GROUNDING,
    Diagnosis,
    compare_results,
    critic_patch,
    diagnose,
    hallucination_patch,
    optimize,
    plan_fixes,
    prompt_defect_patch,
    retrieval_patch,
)
from forgeai.optimizer.loop import UnusableEvaluationError, check_usable, overfitting_warning
from forgeai.runner import AgentTrace

REQUIREMENTS = Requirements(
    agent_name="hr_policy_assistant",
    scope="Answers HR policy questions for shore staff.",
    audience="Shore staff",
    tone="Friendly",
    must_answer_topics=["annual leave", "travel claims"],
    must_refuse_topics=["salary details"],
)
CHECKS = {
    "pass": {"valid_citations": True, "numbers_correct": True},
    "retrieval_miss": {"numbers_correct": False},
    "hallucination": {"no_unsupported_claims": False},
    "prompt_defect": {"numbers_correct": False},
    "refused": {"answered_when_possible": False},
    "answered": {"refused_when_required": False},
}


def make_genome(top_k: int = 4) -> AgentGenome:
    return AgentGenome(
        name="hr_policy_assistant",
        prompt=PromptBlocks(
            role="You are an HR assistant for shore staff.",
            scope="You answer questions about leave and travel.",
            grounding_rule="Answer only from the context and cite chunk ids.",
            refusal_rules="Decline anything outside HR policy politely.",
            tone="Friendly.",
            output_format="Keep answers short and cite chunk ids.",
        ),
        retrieval=RetrievalConfig(chunk_size=60, chunk_overlap=10, top_k=top_k),
    )


def make_case(case_id: str, *, refuse: bool = False, split=EvalSplit.PRACTICE) -> EvalCase:
    return EvalCase(
        case_id=case_id,
        question=f"Question {case_id} about the policy?",
        category=EvalCategory.OUT_OF_SCOPE if refuse else EvalCategory.ANSWERABLE,
        should_refuse=refuse,
        expected_fact_ids=[] if refuse else ["F-001"],
        key_points=[] if refuse else ["18 days"],
        split=split,
    )


def outcome(case: EvalCase, kind: str) -> tuple[AgentTrace, CaseResult]:
    trace = AgentTrace(
        question=case.question,
        answer="An answer.",
        refused=kind == "refused" or (kind == "pass" and case.should_refuse),
        retrieved_fact_ids=[] if kind == "retrieval_miss" else ["F-001"],
        citations=["C-0001"],
    )
    result = CaseResult(
        case_id=case.case_id,
        category=case.category,
        split=case.split,
        passed=kind == "pass",
        judged_by="rules",
        checks=CHECKS[kind],
        reasons=[] if kind == "pass" else [kind],
    )
    return trace, result


def diag(category: str, case_id: str = "E-001") -> Diagnosis:
    return Diagnosis(case_id=case_id, category=category, evidence="x")


# ---------- diagnosis ----------
def test_failures_are_classified_by_evidence():
    case = make_case("E-001")
    for kind, expected in [
        ("retrieval_miss", "retrieval_miss"),
        ("hallucination", "hallucination"),
        ("prompt_defect", "prompt_defect"),
        ("refused", "wrong_refusal"),
    ]:
        trace, result = outcome(case, kind)
        assert diagnose(case, trace, result).category == expected, kind
    refuse_case = make_case("E-002", refuse=True)
    assert diagnose(refuse_case, *outcome(refuse_case, "answered")).category == "wrong_refusal"
    assert diagnose(case, *outcome(case, "pass")) is None
    _, failed = outcome(case, "prompt_defect")
    error_trace = AgentTrace(question="q", error="boom")
    assert diagnose(case, error_trace, failed).category == "agent_error"


def test_plan_fixes_most_frequent_first_and_skips_unfixable():
    diagnoses = [diag("prompt_defect")] * 3 + [diag("hallucination"), diag("retrieval_miss")]
    diagnoses += [diag("agent_error")] * 2
    assert plan_fixes(diagnoses) == ["prompt_defect", "retrieval_miss", "hallucination"]


# ---------- patches ----------
def test_retrieval_patch_follows_a_ladder_and_never_mutates_the_original():
    original = make_genome(top_k=4)
    diagnoses = [diag("retrieval_miss")]
    v1, patch = retrieval_patch(original, diagnoses, version=1)
    assert (v1.retrieval.top_k, v1.version) == (6, 1)
    assert patch.addressed_cases == ["E-001"]
    assert original.retrieval.top_k == 4
    genome = v1
    while (proposal := retrieval_patch(genome, diagnoses, version=9)) is not None:
        genome = proposal[0]
    assert genome.retrieval.top_k == 8
    assert genome.retrieval.chunk_size == 300


def test_code_owned_prompt_patches_apply_only_once():
    v1, patch = hallucination_patch(make_genome(), [diag("hallucination")], version=1)
    assert STRICT_GROUNDING.strip() in v1.prompt.grounding_rule
    assert patch.before != patch.after
    assert hallucination_patch(v1, [diag("hallucination")], version=2) is None

    v1, _ = prompt_defect_patch(make_genome(), [diag("prompt_defect")], version=1)
    assert PRECISION.strip() in v1.prompt.output_format
    assert prompt_defect_patch(v1, [diag("prompt_defect")], version=2) is None


def test_critic_patch_uses_evidence_and_keeps_every_topic():
    refuse_case = make_case("E-002", refuse=True)
    trace = AgentTrace(question=refuse_case.question, answer="Your salary is 5 lakh per year.")
    llm = FakeLLM(
        [
            json.dumps(
                {"new_text": "Politely decline questions about pay and bonuses.", "rationale": "r"}
            )
        ]
    )
    genome, patch = critic_patch(
        make_genome(),
        [diag("wrong_refusal", "E-002")],
        {"E-002": refuse_case},
        {"E-002": trace},
        REQUIREMENTS,
        llm=llm,
        model="m",
        version=1,
    )
    assert patch.target == "prompt.refusal_rules"
    assert "salary details" in genome.prompt.refusal_rules  # appended by code
    assert "Your salary is 5 lakh" in llm.calls[0][-1].content  # the critic saw the evidence


def test_compare_results_finds_fixes_and_regressions():
    def result(case_id: str, passed: bool) -> CaseResult:
        return CaseResult(
            case_id=case_id,
            category=EvalCategory.ANSWERABLE,
            split=EvalSplit.PRACTICE,
            passed=passed,
            judged_by="rules",
        )

    before = [result("E-001", True), result("E-002", False)]
    after = [result("E-001", False), result("E-002", True)]
    assert compare_results(before, after) == (["E-002"], ["E-001"])


# ---------- the whole loop ----------
def test_optimize_accepts_improvements_rolls_back_the_rest_and_hides_hidden(tmp_path: Path):
    cases = [make_case(f"E-00{i}") for i in range(1, 5)]
    cases.append(make_case("E-005", split=EvalSplit.HIDDEN))
    eval_set = EvalSet(cases=cases)
    settings = Settings(_env_file=None)
    calls: list[tuple[int, int, bool]] = []

    def evaluate(genome: AgentGenome, subset: EvalSet, calibration):
        calls.append((genome.version, len(subset.cases), calibration is not None))

        def kind(case: EvalCase) -> str:
            if case.case_id == "E-001":  # fixed by retrieving more chunks
                return "pass" if genome.retrieval.top_k >= 6 else "retrieval_miss"
            if case.case_id == "E-002":  # never fixable
                return "retrieval_miss"
            if case.case_id == "E-003":  # fixed by the stricter grounding rule
                strict = STRICT_GROUNDING.strip() in genome.prompt.grounding_rule
                return "pass" if strict else "hallucination"
            return "pass"

        pairs = [outcome(case, kind(case)) for case in subset.cases]
        traces = [trace for trace, _ in pairs]
        results = [result for _, result in pairs]
        calibration = calibration or Calibration(agreement=1.0, trusted=True)
        card = summarize(
            results, traces, calibration, version=genome.version, settings=settings, judge_tokens=0
        )
        return Evaluation(traces=traces, results=results, calibration=calibration, scorecard=card)

    result = optimize(
        make_genome(),
        eval_set,
        REQUIREMENTS,
        evaluate=evaluate,
        llm=FakeLLM([]),
        settings=settings,
        run_dir=tmp_path,
    )
    log = result.log
    assert [it.accepted for it in log.iterations] == [True, False, True]
    assert [it.patch.target for it in log.iterations] == [
        "retrieval",
        "retrieval",
        "prompt.grounding_rule",
    ]
    assert log.iterations[0].fixed_cases == ["E-001"]
    assert log.baseline.practice_score == 0.25
    assert log.final.practice_score == 0.75
    assert result.best.version == 3
    assert calls[0] == (0, 5, False)  # baseline: full exam, calibrates the judge
    assert all(count == 4 for _version, count, _cal in calls[1:-1])  # iterations: practice only
    assert calls[-1] == (3, 5, True)  # final: full exam, reused calibration
    assert (tmp_path / "iteration_log.json").exists()
    assert (tmp_path / "agent_final.json").exists()


def test_optimizer_stops_early_when_the_token_budget_would_be_exceeded(tmp_path: Path):
    cases = [make_case(f"E-00{i}") for i in range(1, 5)]
    cases.append(make_case("E-005", split=EvalSplit.HIDDEN))
    settings = Settings(_env_file=None)

    def evaluate(genome: AgentGenome, subset: EvalSet, calibration):
        pairs = [outcome(case, "retrieval_miss") for case in subset.cases]
        traces = [trace.model_copy(update={"tokens": 100}) for trace, _ in pairs]
        results = [result for _, result in pairs]
        calibration = calibration or Calibration(agreement=1.0, trusted=True)
        card = summarize(results, traces, calibration, version=0, settings=settings, judge_tokens=0)
        return Evaluation(traces=traces, results=results, calibration=calibration, scorecard=card)

    result = optimize(
        make_genome(), EvalSet(cases=cases), REQUIREMENTS, evaluate=evaluate,
        llm=FakeLLM([]), settings=settings, token_budget=300,
    )  # fmt: skip
    assert result.log.iterations == []
    assert "token budget" in result.log.stop_reason
    assert result.best.version == 0


def _evaluation(errors: int, ok: int):
    traces = [SimpleNamespace(error="Groq 503")] * errors + [SimpleNamespace(error=None)] * ok
    return SimpleNamespace(traces=traces)  # check_usable only looks at .traces[*].error


def test_mostly_errored_evaluation_stops_the_run():
    with pytest.raises(UnusableEvaluationError, match="3 of 4"):
        check_usable(_evaluation(errors=3, ok=1))


def test_a_few_errors_are_still_usable():
    evaluation = _evaluation(errors=1, ok=3)
    assert check_usable(evaluation) is evaluation


def _scored(practice: tuple[int, int], hidden: tuple[int, int]):
    def rows(split, passed, total):
        return [SimpleNamespace(split=split, passed=i < passed) for i in range(total)]

    return SimpleNamespace(
        results=rows(EvalSplit.PRACTICE, *practice) + rows(EvalSplit.HIDDEN, *hidden)
    )


def test_one_case_hidden_wobble_is_not_overfitting():
    # The real ship_spares numbers: practice 18 -> 19, hidden 9 -> 8.
    assert overfitting_warning(_scored((18, 22), (9, 9)), _scored((19, 22), (8, 9))) is None


def test_real_hidden_drop_is_flagged():
    warning = overfitting_warning(_scored((18, 22), (9, 9)), _scored((20, 22), (6, 9)))
    assert warning is not None and "by 3 cases" in warning


def _fixed_evaluator(kinds: dict[str, str], settings: Settings):
    """Each case always ends the same way, whatever the patch: no round can improve."""

    def evaluate(genome: AgentGenome, subset: EvalSet, calibration):
        pairs = [outcome(case, kinds.get(case.case_id, "pass")) for case in subset.cases]
        traces = [trace for trace, _ in pairs]
        results = [result for _, result in pairs]
        calibration = calibration or Calibration(agreement=1.0, trusted=True)
        card = summarize(
            results, traces, calibration, version=genome.version, settings=settings, judge_tokens=0
        )
        return Evaluation(traces=traces, results=results, calibration=calibration, scorecard=card)

    return evaluate


def test_optimizer_stops_when_iterations_stop_paying_for_themselves():
    kinds = {"E-001": "retrieval_miss", "E-002": "hallucination", "E-003": "prompt_defect"}
    cases = [make_case(case_id) for case_id in kinds]
    cases.append(make_case("E-004", split=EvalSplit.HIDDEN))
    settings = Settings(_env_file=None)
    result = optimize(
        make_genome(), EvalSet(cases=cases), REQUIREMENTS,
        evaluate=_fixed_evaluator(kinds, settings), llm=FakeLLM([]), settings=settings,
    )  # fmt: skip
    # Round 1 (retrieval) and round 2 (grounding) both fail, so round 3 is never paid for.
    assert len(result.log.iterations) == 2
    assert not any(item.accepted for item in result.log.iterations)
    assert "stopped paying for itself" in result.log.stop_reason


def test_optimizer_respects_the_time_budget():
    kinds = {"E-001": "retrieval_miss"}
    cases = [make_case("E-001"), make_case("E-002", split=EvalSplit.HIDDEN)]
    settings = Settings(_env_file=None)
    ticks = itertools.count(0, 10)  # a fake clock: every reading is 10 seconds later
    result = optimize(
        make_genome(), EvalSet(cases=cases), REQUIREMENTS,
        evaluate=_fixed_evaluator(kinds, settings), llm=FakeLLM([]), settings=settings,
        time_budget_s=5, clock=lambda: next(ticks),
    )  # fmt: skip
    assert result.log.iterations == []
    assert "time budget" in result.log.stop_reason
