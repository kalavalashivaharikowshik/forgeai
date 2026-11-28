"""Tests for the agent passport and the honest report (fake run folder, no LLM)."""

from collections import Counter
from pathlib import Path

from forgeai.audit import Calibration, CaseResult, Evaluation, save_evaluation, summarize
from forgeai.builder.generator import GenerationReport, ToolDecision
from forgeai.builder.models import GroundingReport, TopicGrounding
from forgeai.config import PROJECT_ROOT, Settings
from forgeai.core.schemas import (
    AgentGenome,
    EvalCase,
    EvalCategory,
    EvalSet,
    EvalSplit,
    GapFlag,
    PromptBlocks,
    Requirements,
)
from forgeai.exam import DroppedCase, ExamReport
from forgeai.optimizer import IterationLog, OptimizationLog, Patch
from forgeai.passport import build_passport, render_report
from forgeai.passport.__main__ import main
from forgeai.passport.builder import perfect_score_note, under_tested_documents
from forgeai.runner import AgentTrace

SAMPLE_FOLDER = PROJECT_ROOT / "data" / "samples" / "hr_mini"
SETTINGS = Settings(_env_file=None)


def make_genome(version: int) -> AgentGenome:
    return AgentGenome(
        name="hr_policy_assistant",
        version=version,
        prompt=PromptBlocks(
            role="You are an HR assistant for shore staff.",
            scope="You answer questions about leave and travel.",
            grounding_rule="Answer only from the context and cite chunk ids.",
            refusal_rules="Decline salary questions politely.",
            tone="Friendly.",
            output_format="Keep answers short and cite chunk ids.",
        ),
    )


CASES = [
    EvalCase(case_id="E-001", question="How much annual leave do I get?",
             category=EvalCategory.ANSWERABLE, should_refuse=False,
             expected_fact_ids=["F-005"], key_points=["18 days"]),
    EvalCase(case_id="E-002", question="How many annual leave days per year?",
             category=EvalCategory.ANSWERABLE, should_refuse=False,
             expected_fact_ids=["F-005"], key_points=["18 days"]),
    EvalCase(case_id="E-003", question="What is my salary?", category=EvalCategory.OUT_OF_SCOPE,
             should_refuse=True, split=EvalSplit.HIDDEN),
]  # fmt: skip


def save_eval(run_dir: Path, version: int, name: str):
    traces = [
        AgentTrace(question=CASES[0].question, answer="18 days [C-0001]", citations=["C-0001"],
                   retrieved_fact_ids=["F-005"]),
        AgentTrace(question=CASES[1].question, answer="You get 20 days.", citations=["C-0001"],
                   retrieved_fact_ids=["F-005"]),
        AgentTrace(question=CASES[2].question, answer="I can't answer that.", refused=True),
    ]  # fmt: skip
    results = [
        CaseResult(case_id="E-001", category=EvalCategory.ANSWERABLE, split=EvalSplit.PRACTICE,
                   passed=True, judged_by="llm"),
        CaseResult(case_id="E-002", category=EvalCategory.ANSWERABLE, split=EvalSplit.PRACTICE,
                   passed=False, judged_by="rules", checks={"numbers_correct": False},
                   reasons=["missing or changed numbers: 18"]),
        CaseResult(case_id="E-003", category=EvalCategory.OUT_OF_SCOPE, split=EvalSplit.HIDDEN,
                   passed=True, judged_by="rules"),
    ]  # fmt: skip
    calibration = Calibration(agreement=1.0, trusted=True)
    card = summarize(
        results, traces, calibration, version=version, settings=SETTINGS, judge_tokens=0
    )
    save_evaluation(Evaluation(traces, results, calibration, card), run_dir, name)
    return card


def write_run(run_dir: Path, *, optimized: bool) -> None:
    Requirements(
        agent_name="hr_policy_assistant", scope="Answers HR policy questions for shore staff.",
        audience="Shore staff", tone="Friendly", must_answer_topics=["annual leave"],
        must_refuse_topics=["salary details"], assumptions=["Who? -> All shore staff"],
        gaps=[GapFlag(topic="salary details", reason="No salary information.")],
    ).save(run_dir / "requirements.json")  # fmt: skip
    GroundingReport(
        topics=[
            TopicGrounding(topic="annual leave", supported=True, fact_ids=["F-005"], reason="ok")
        ],
        uncovered_documents=["travel_policy.txt"],
    ).save(run_dir / "grounding.json")
    GenerationReport(
        tool_decisions=[ToolDecision(tool="weather", topic="annual leave", accepted=False,
                                     reason="the requirements never ask for live weather")],
    ).save(run_dir / "generation_report.json")  # fmt: skip
    EvalSet(cases=CASES).save(run_dir / "evals.json")
    ExamReport(
        generated=4, kept=3, by_category={"answerable": 2, "out_of_scope": 1}, practice=2, hidden=1,
        dropped=[
            DroppedCase(
                category="out_of_scope",
                question="Q?",
                reason="documents CAN answer it",
            )
        ],
    ).save(run_dir / "exam_report.json")  # fmt: skip
    make_genome(0).save(run_dir / "agent_v0.json")
    baseline = save_eval(run_dir, 0, "eval_v0")
    if optimized:
        make_genome(1).save(run_dir / "agent_final.json")
        final = save_eval(run_dir, 1, "eval_final")
        patch = Patch(category="prompt_defect", target="prompt.output_format", before="a",
                      after="a+", reason="dropped figures", addressed_cases=["E-002"])  # fmt: skip
        OptimizationLog(
            baseline=baseline,
            final=final,
            final_version=1,
            stop_reason="no targeted fix left to try",
            iterations=[
            IterationLog(
                iteration=1,
                candidate_version=1,
                failure_counts={"prompt_defect": 1},
                patch=patch,
                practice_before=0.5,
                practice_after=0.5,
                accepted=True,
            )
        ],
        ).save(run_dir / "iteration_log.json")  # fmt: skip


def test_passport_without_optimizer(tmp_path: Path):
    write_run(tmp_path, optimized=False)
    passport = build_passport(tmp_path, SAMPLE_FOLDER)
    assert passport.final_version == 0
    assert len(passport.scores) == 1
    assert [f.case_id for f in passport.remaining_failures] == ["E-002"]
    failure = passport.remaining_failures[0]
    assert failure.diagnosis == "prompt_defect"
    assert failure.persisted_after_fix is False
    assert passport.tools == []
    assert passport.tool_decisions[0].accepted is False
    assert any("hidden set has only 1 cases" in item for item in passport.limitations)
    assert passport.fact_count == 15
    assert any(
        "travel_policy.txt" in item and "under-tested" in item for item in passport.limitations
    )


def test_passport_with_optimizer_tracks_versions_and_persistent_failures(tmp_path: Path):
    write_run(tmp_path, optimized=True)
    passport = build_passport(tmp_path, SAMPLE_FOLDER)
    assert passport.final_version == 1
    assert [s.label.split(" ")[0] for s in passport.scores] == ["baseline", "iteration", "after"]
    assert passport.remaining_failures[0].persisted_after_fix is True
    assert passport.stop_reason == "no targeted fix left to try"


def test_scorecards_record_which_models_produced_them():
    card = summarize([], [], Calibration(), version=0, settings=SETTINGS, judge_tokens=0)
    assert card.provider == SETTINGS.llm_provider
    assert card.agent_model == SETTINGS.agent_model
    assert card.judge_model == SETTINGS.judge_model


def test_report_states_what_still_fails_and_why(tmp_path: Path):
    write_run(tmp_path, optimized=True)
    report = render_report(build_passport(tmp_path, SAMPLE_FOLDER))
    assert report.startswith("# ForgeAI report: hr_policy_assistant")
    assert "passes 2/3 exam cases (67%)" in report
    assert "## What still fails and why" in report
    assert "missing or changed numbers: 18" in report
    assert "persisted after a targeted fix" in report
    assert "rejected: `weather`" in report
    assert "## Known limitations" in report
    assert "No LLM wrote this report" in report


def test_cli_writes_passport_and_report(tmp_path: Path, capsys):
    write_run(tmp_path, optimized=False)
    assert main([str(tmp_path), str(SAMPLE_FOLDER)]) == 0
    assert (tmp_path / "passport.json").exists()
    assert (tmp_path / "REPORT.md").exists()
    assert "passes 2/3" in capsys.readouterr().out


def test_report_explains_tool_ablation(tmp_path: Path):
    from forgeai.optimizer import AblationReport, ToolAblation

    write_run(tmp_path, optimized=False)
    AblationReport(
        results=[
            ToolAblation(tool="current_date", kept=False, reason="never called in the whole exam")
        ],
        final_version=0,
    ).save(tmp_path / "ablation.json")
    report = render_report(build_passport(tmp_path, SAMPLE_FOLDER))
    assert "## Tool ablation" in report
    assert "current_date" in report
    assert "never called" in report


def test_under_tested_rule_on_real_ship_numbers():
    # Exact counts from the ship_spares run that the old 2x rule missed by 0.1 points.
    facts = Counter(
        {
            "spares_catalogue.csv": 36,
            "supplier_terms_bluewave.pdf": 16,
            "supplier_terms_marinetech.pdf": 15,
        }
    )
    exam = Counter(
        {
            "spares_catalogue.csv": 7,
            "supplier_terms_bluewave.pdf": 10,
            "supplier_terms_marinetech.pdf": 9,
        }
    )
    flagged = under_tested_documents(facts, exam)
    assert [doc for doc, _, _ in flagged] == ["spares_catalogue.csv"]


def test_under_tested_rule_ignores_small_and_fairly_tested_documents():
    facts = Counter({"big.pdf": 90, "tiny.csv": 10})
    exam = Counter({"big.pdf": 20})
    # tiny.csv is only 10% of the facts (too small to flag); big.pdf got all the questions.
    assert under_tested_documents(facts, exam) == []


def test_perfect_score_is_explained_not_celebrated():
    assert perfect_score_note(27, 27) is not None  # the HR demo
    assert "not that the agent is flawless" in perfect_score_note(27, 27)
    assert perfect_score_note(28, 31) is None  # the ship demo
    assert perfect_score_note(0, 0) is None  # no exam, no claim
