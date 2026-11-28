"""Tests for the intake interviewer, scope policy and groundability guard (FakeLLM only)."""

import json
from pathlib import Path

import pytest

from forgeai.builder import (
    ClarifyingQuestion,
    ConsoleRequester,
    GroundabilityError,
    GroundingReport,
    QAPair,
    RefusedTopic,
    RequirementsDraft,
    ScriptedRequester,
    StandInRequester,
    TopicGrounding,
    apply_scope_policy,
    build_doc_map,
    build_requirements,
    check_groundability,
    clean_topic,
    find_uncovered_documents,
    generate_questions,
    run_intake,
    save_intake,
)
from forgeai.builder.guard import _calculation_verdict
from forgeai.config import PROJECT_ROOT, Settings
from forgeai.core.llm import FakeLLM
from forgeai.core.prompts import load_prompt
from forgeai.core.retrieval import HashEmbedder
from forgeai.core.schemas import FactLedger
from forgeai.ledger import build_ledger_from_folder

SAMPLE_FOLDER = PROJECT_ROOT / "data" / "samples" / "hr_mini"

QUESTION = ClarifyingQuestion(
    question="Who will use the assistant?",
    why="Sets the audience.",
    default_answer="All shore staff",
)

QUESTIONS_JSON = json.dumps(
    {
        "questions": [
            {
                "question": f"Question number {i}?",
                "why": "Needed.",
                "default_answer": f"Default {i}",
            }
            for i in range(1, 6)
        ]
    }
)
DRAFT_JSON = json.dumps(
    {
        "agent_name": "HR Policy Assistant",
        "scope": "Answers HR policy questions for shore staff.",
        "audience": "Shore staff",
        "tone": "Friendly and professional",
        "must_answer_topics": ["sick leave", "salary"],
        "must_refuse_topics": [{"topic": "legal advice", "source": "safety"}],
    }
)
GUARD_JSON = json.dumps(
    {
        "verdicts": [
            {
                "topic": "sick leave",
                "supported": True,
                "fact_ids": ["F-008"],
                "reason": "Sick leave days are stated.",
            },
            {"topic": "salary", "supported": False, "fact_ids": [], "reason": "No salary info."},
        ]
    }
)


@pytest.fixture(scope="module")
def ledger() -> FactLedger:
    return build_ledger_from_folder(SAMPLE_FOLDER)[0]


def make_draft(**overrides) -> RequirementsDraft:
    data = json.loads(DRAFT_JSON)
    data.update(overrides)
    return RequirementsDraft(**data)


def build(draft: RequirementsDraft, report: GroundingReport, transcript=None):
    return build_requirements(draft, apply_scope_policy(draft), report, transcript or [])


# ---------- document map and prompts ----------
def test_doc_map_lists_documents_sections_and_samples(ledger):
    doc_map = build_doc_map(ledger)
    assert "- holiday_calendar.csv: 3 facts" in doc_map
    assert (
        "sections: Leave Policy for Shore Staff, Annual leave, Sick leave, Casual leave" in doc_map
    )
    assert 'e.g. "' in doc_map


def test_load_prompt_fills_placeholders():
    assert "at most 3 clarifying questions" in load_prompt("intake_questions", max_questions=3)


def test_load_prompt_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_prompt("does_not_exist")


def test_every_prompt_file_loads():
    prompt_files = sorted((PROJECT_ROOT / "prompts").glob("*.md"))
    assert len(prompt_files) >= 3
    for path in prompt_files:
        text = load_prompt(path.stem, max_questions=5, target_words=450, style="x", count=5)
        assert "$" not in text, f"Unfilled placeholder in {path.name}"


# ---------- interviewer ----------
def test_generate_questions_never_exceeds_the_limit():
    llm = FakeLLM([QUESTIONS_JSON])
    questions = generate_questions(llm, brief="b", doc_map="m", model="m", max_questions=2)
    assert len(questions) == 2


def test_zero_questions_skips_the_llm():
    llm = FakeLLM([])
    assert generate_questions(llm, brief="b", doc_map="m", model="m", max_questions=0) == []
    assert llm.calls == []


# ---------- requesters ----------
def test_stand_in_accepts_default_as_assumption():
    qa = StandInRequester().answer(QUESTION)
    assert qa.answer == "All shore staff"
    assert qa.assumed is True


def test_scripted_requester_falls_back_to_default():
    requester = ScriptedRequester(["Managers only"])
    assert requester.answer(QUESTION) == QAPair(
        question=QUESTION.question, answer="Managers only", assumed=False
    )
    assert requester.answer(QUESTION).assumed is True


def test_console_requester_typed_answer_and_enter_for_default():
    replies = iter(["Managers only", ""])
    requester = ConsoleRequester(input_fn=lambda prompt: next(replies), print_fn=lambda text: None)
    assert requester.answer(QUESTION).answer == "Managers only"
    accepted = requester.answer(QUESTION)
    assert accepted.answer == "All shore staff"
    assert accepted.assumed is False  # a human pressed Enter: a decision, not an assumption


# ---------- scope policy ----------
def test_clean_topic_turns_snake_case_into_words():
    assert clean_topic("annual_leave") == "annual leave"
    assert clean_topic("  sick   leave ") == "sick leave"


def test_refusal_from_an_assumption_goes_back_into_scope():
    draft = make_draft(
        must_refuse_topics=[
            RefusedTopic(topic="travel_policy", source="assumed_default"),
            RefusedTopic(topic="legal advice", source="safety"),
        ]
    )
    scoped = apply_scope_policy(draft)
    assert "travel policy" in scoped.must_answer
    assert scoped.must_refuse == ["legal advice"]
    assert len(scoped.notes) == 1
    assert "travel policy" in scoped.notes[0]


def test_refusals_from_brief_and_requester_are_respected():
    draft = make_draft(
        must_refuse_topics=[
            RefusedTopic(topic="payroll", source="brief"),
            RefusedTopic(topic="travel policy", source="requester"),
        ]
    )
    scoped = apply_scope_policy(draft)
    assert scoped.must_refuse == ["payroll", "travel policy"]
    assert "travel policy" not in scoped.must_answer
    assert scoped.notes == []


# ---------- groundability guard ----------
def test_guard_accepts_support_backed_by_shown_facts(ledger):
    reply = {
        "verdicts": [
            {"topic": "sick leave", "supported": True, "fact_ids": ["F-008"], "reason": "Stated."}
        ]
    }
    report = check_groundability(
        ["sick leave"], ledger, llm=FakeLLM([json.dumps(reply)]), embedder=HashEmbedder(), model="m"
    )
    assert report.topics[0].supported is True
    assert report.topics[0].fact_ids == ["F-008"]


def test_guard_overrules_support_without_valid_citations(ledger):
    reply = {
        "verdicts": [
            {"topic": "salary", "supported": True, "fact_ids": ["F-999"], "reason": "Trust me."}
        ]
    }
    report = check_groundability(
        ["salary"], ledger, llm=FakeLLM([json.dumps(reply)]), embedder=HashEmbedder(), model="m"
    )
    assert report.topics[0].supported is False
    assert "no valid facts" in report.topics[0].reason


def test_guard_treats_missing_verdict_as_unsupported(ledger):
    report = check_groundability(
        ["sick leave"],
        ledger,
        llm=FakeLLM([json.dumps({"verdicts": []})]),
        embedder=HashEmbedder(),
        model="m",
    )
    assert report.topics[0].supported is False


def test_guard_shows_candidate_facts_from_every_document(ledger):
    reply = {
        "verdicts": [
            {"topic": "sick leave", "supported": True, "fact_ids": ["F-008"], "reason": "Stated."}
        ]
    }
    report = check_groundability(
        ["sick leave"], ledger, llm=FakeLLM([json.dumps(reply)]), embedder=HashEmbedder(), model="m"
    )
    docs = {ledger.get(fid).source_doc for fid in report.topics[0].candidate_fact_ids}
    assert docs == {"holiday_calendar.csv", "leave_policy.md", "travel_policy.txt"}


def test_uncovered_documents_are_detected(ledger):
    report = GroundingReport(
        topics=[TopicGrounding(topic="sick leave", supported=True, fact_ids=["F-008"], reason="ok")]
    )
    assert find_uncovered_documents(report, ledger) == ["holiday_calendar.csv", "travel_policy.txt"]


# ---------- building the final requirements ----------
def test_gaps_move_to_refuse_and_assumptions_are_recorded():
    report = GroundingReport(
        topics=[
            TopicGrounding(topic="sick leave", supported=True, fact_ids=["F-008"], reason="ok"),
            TopicGrounding(topic="salary", supported=False, reason="No salary info."),
        ]
    )
    transcript = [QAPair(question="Who?", answer="All shore staff", assumed=True)]
    requirements = build(make_draft(), report, transcript)
    assert requirements.agent_name == "hr_policy_assistant"
    assert requirements.must_answer_topics == ["sick leave"]
    assert requirements.must_refuse_topics == ["legal advice", "salary"]
    assert [gap.topic for gap in requirements.gaps] == ["salary"]
    assert requirements.assumptions == ["Who? -> All shore staff"]


def test_no_supported_topics_raises():
    report = GroundingReport(
        topics=[
            TopicGrounding(topic="sick leave", supported=False, reason="none"),
            TopicGrounding(topic="salary", supported=False, reason="none"),
        ]
    )
    with pytest.raises(GroundabilityError):
        build(make_draft(), report)


def test_topic_in_both_draft_lists_is_refused():
    draft = make_draft(must_answer_topics=["sick leave", "legal advice"])
    report = GroundingReport(
        topics=[
            TopicGrounding(topic="sick leave", supported=True, fact_ids=["F-008"], reason="ok"),
            TopicGrounding(topic="legal advice", supported=True, fact_ids=["F-004"], reason="ok"),
        ]
    )
    requirements = build(draft, report)
    assert requirements.must_answer_topics == ["sick leave"]
    assert "legal advice" in requirements.must_refuse_topics


# ---------- full intake ----------
def test_run_intake_end_to_end_and_save(ledger, tmp_path: Path):
    llm = FakeLLM([QUESTIONS_JSON, DRAFT_JSON, GUARD_JSON])
    result = run_intake(
        "I need an HR assistant for shore staff, including salary questions.",
        ledger,
        llm=llm,
        embedder=HashEmbedder(),
        requester=StandInRequester(),
        settings=Settings(_env_file=None),
    )
    assert len(llm.calls) == 3  # questions, draft, guard
    assert len(result.transcript) == 5
    assert len(result.requirements.assumptions) == 5
    assert [gap.topic for gap in result.requirements.gaps] == ["salary"]
    assert result.grounding.uncovered_documents == ["holiday_calendar.csv", "travel_policy.txt"]

    save_intake(result, tmp_path)
    for name in ("requirements.json", "grounding.json", "intake_transcript.json"):
        assert (tmp_path / name).exists()


HR_MINI_IDS = [f"F-{i:03d}" for i in range(1, 16)]  # hr_mini has 15 facts


def test_calculation_topic_is_overruled_when_documents_have_numbers():
    ledger, _ = build_ledger_from_folder(SAMPLE_FOLDER)
    verdict = _calculation_verdict("leave balance calculation", HR_MINI_IDS, ledger)
    assert verdict is not None and verdict.supported
    assert verdict.fact_ids and set(verdict.fact_ids) <= set(HR_MINI_IDS)
    assert "Overruled by code" in verdict.reason


def test_non_calculation_topic_is_never_overruled():
    ledger, _ = build_ledger_from_folder(Path("data/samples/hr_mini"))
    assert _calculation_verdict("dress code", HR_MINI_IDS, ledger) is None
    assert _calculation_verdict("order total calculation", [], ledger) is None  # no numbers shown
