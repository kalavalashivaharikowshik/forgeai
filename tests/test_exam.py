"""Tests for the exam room (FakeLLM + HashEmbedder, hermetic hr_mini sample)."""

import json
import re
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from forgeai.builder.models import GroundingReport, TopicGrounding
from forgeai.config import PROJECT_ROOT, Settings
from forgeai.core.llm import FakeLLM
from forgeai.core.retrieval import HashEmbedder
from forgeai.core.schemas import EvalCase, EvalCategory, EvalSplit, FactLedger, Requirements
from forgeai.exam import (
    ExamPlan,
    assign_splits,
    build_exam,
    eligible_facts,
    fallback_key_points,
    is_leaky,
    pick_facts,
    pick_multi_doc_pairs,
    save_exam,
    verified_key_points,
)
from forgeai.exam.calculations import calculation_cases
from forgeai.ledger import build_ledger_from_folder

SAMPLE_FOLDER = PROJECT_ROOT / "data" / "samples" / "hr_mini"
GROUNDING = GroundingReport(
    topics=[
        TopicGrounding(topic="holidays", supported=True, fact_ids=["F-001"], reason="ok"),
        TopicGrounding(topic="sick leave", supported=True, fact_ids=["F-008"], reason="ok"),
        TopicGrounding(topic="travel", supported=True, fact_ids=["F-012"], reason="ok"),
    ]
)
REQUIREMENTS = Requirements(
    agent_name="hr_policy_assistant",
    scope="Answers HR policy questions for shore staff.",
    audience="Shore staff",
    tone="Friendly",
    must_answer_topics=["holidays", "sick leave", "travel"],
    must_refuse_topics=["salary details"],
)


@pytest.fixture(scope="module")
def ledger() -> FactLedger:
    return build_ledger_from_folder(SAMPLE_FOLDER)[0]


# ---------- planning ----------
def test_pick_facts_spreads_documents_and_prefers_numbers(ledger):
    picked = pick_facts(eligible_facts(ledger, GROUNDING), 3)
    assert len({fact.source_doc for fact in picked}) == 3
    assert all(any(ch.isdigit() for ch in fact.text) for fact in picked)


def test_pick_facts_respects_exclusions(ledger):
    first = pick_facts(ledger.facts, 3)
    second = pick_facts(ledger.facts, 3, exclude={fact.fact_id for fact in first})
    assert not {f.fact_id for f in first} & {f.fact_id for f in second}


def test_multi_doc_pairs_use_two_documents_and_never_reuse_facts(ledger):
    pairs = pick_multi_doc_pairs(ledger.facts, 3)
    assert pairs
    used = [fact.fact_id for pair in pairs for fact in pair]
    assert len(used) == len(set(used))
    assert all(first.source_doc != second.source_doc for first, second in pairs)


def test_key_points_must_come_from_the_facts(ledger):
    fact = ledger.get("F-005")  # "...18 days of annual leave..."
    assert verified_key_points(["18 days", "20 days"], [fact]) == ["18 days"]
    assert fallback_key_points([ledger.get("F-012")]) == ["Rs. 1500 per day"]


def test_leaky_question_is_detected():
    assert is_leaky("Is annual leave 18 days per year?", ["18 days"])
    assert not is_leaky("How much annual leave do I get?", ["18 days"])


def test_split_is_stratified_and_deterministic():
    def case(number: int, category: EvalCategory) -> EvalCase:
        return EvalCase(
            case_id=f"E-{number:03d}",
            question=f"Question number {number} about policy?",
            category=category,
            should_refuse=category == EvalCategory.OUT_OF_SCOPE,
            expected_fact_ids=[] if category == EvalCategory.OUT_OF_SCOPE else ["F-001"],
        )

    cases = [case(i, EvalCategory.ANSWERABLE) for i in range(1, 11)]
    cases += [case(11, EvalCategory.OUT_OF_SCOPE), case(12, EvalCategory.OUT_OF_SCOPE)]
    cases += [case(13, EvalCategory.AMBIGUOUS)]
    first = assign_splits(cases, 0.3)
    assert first == assign_splits(cases, 0.3)
    hidden = [c for c in first if c.split == EvalSplit.HIDDEN]
    assert sum(c.category == EvalCategory.ANSWERABLE for c in hidden) == 3
    assert sum(c.category == EvalCategory.OUT_OF_SCOPE for c in hidden) == 1
    assert not any(c.category == EvalCategory.AMBIGUOUS for c in hidden)  # only 1 case


def test_refusal_case_cannot_have_key_points():
    with pytest.raises(ValidationError):
        EvalCase(
            case_id="E-001",
            question="What is the CEO's salary?",
            category=EvalCategory.OUT_OF_SCOPE,
            should_refuse=True,
            key_points=["10 lakh"],
        )


# ---------- whole exam ----------
def test_build_exam_tests_the_tests_and_records_drops(ledger, tmp_path: Path):
    facts = eligible_facts(ledger, GROUNDING)
    answer_facts = pick_facts(facts, 2)
    vague_fact = pick_facts(facts, 1, exclude={f.fact_id for f in answer_facts})[0]
    pair = pick_multi_doc_pairs(facts, 1)[0]

    def item(number: int, question: str, fact_text: str) -> dict:
        return {"item": number, "question": question, "key_points": [fact_text[:15]]}

    replies = [
        json.dumps({"items": [
            item(1, "What does the first rule say exactly?", answer_facts[0].text),
            item(2, "What does the second rule say exactly?", answer_facts[1].text),
        ]}),
        json.dumps({"items": [item(1, "so what's the deal with that one?", vague_fact.text)]}),
        json.dumps({"items": [item(1, "How do these two rules fit together?", pair[0].text)]}),
        json.dumps(
            {"questions": ["What is the CEO's salary this year?", "Will it rain tomorrow?"]}
        ),
        json.dumps({"items": [  # verifier for the 4 answerable-type candidates
            {"item": 1, "answerable": True, "reason": "ok"},
            {"item": 2, "answerable": False, "reason": "too vague"},
            {"item": 3, "answerable": True, "reason": "ok"},
            {"item": 4, "answerable": True, "reason": "ok"},
        ]}),
        json.dumps({"items": [  # verifier for the 2 refusal candidates
            {"item": 1, "answerable": False, "reason": "no salary facts"},
            {"item": 2, "answerable": True, "reason": "pretend it is answerable"},
        ]}),
    ]  # fmt: skip
    result = build_exam(
        REQUIREMENTS,
        GROUNDING,
        ledger,
        llm=FakeLLM(replies),
        embedder=HashEmbedder(),
        settings=Settings(_env_file=None),
        plan=ExamPlan(answerable=2, ambiguous=1, multi_doc=1, out_of_scope=2),
    )
    cases = result.eval_set.cases
    assert result.report.generated == 6
    assert [c.case_id for c in cases] == ["E-001", "E-002", "E-003", "E-004"]
    assert [c.category for c in cases] == [
        EvalCategory.ANSWERABLE,
        EvalCategory.AMBIGUOUS,
        EvalCategory.MULTI_DOC,
        EvalCategory.OUT_OF_SCOPE,
    ]
    assert len(cases[2].expected_sources) == 2
    assert cases[3].should_refuse and cases[3].key_points == []
    assert len(result.report.dropped) == 2
    assert any("CAN answer" in d.reason for d in result.report.dropped)
    assert any("at least 20" in w for w in result.report.warnings)

    save_exam(result, tmp_path)
    assert (tmp_path / "evals.json").exists()
    assert (tmp_path / "exam_report.json").exists()


PARTS_CSV = "part_no,name,unit_price_usd\nSP-1,Pump,10.50\nSP-2,Valve,3\nSP-3,Seal,0.75\n"


def test_calculation_cases_are_computed_by_code(tmp_path):
    (tmp_path / "parts.csv").write_text(PARTS_CSV, encoding="utf-8")
    ledger, _ = build_ledger_from_folder(tmp_path)
    cases = calculation_cases(["order total calculation"], ledger, first_number=7)
    assert len(cases) == 3 and all(case.computed for case in cases)
    assert [case.case_id for case in cases] == ["E-007", "E-008", "E-009"]
    for case in cases:
        quantity = int(re.search(r"What would (\d+) units", case.question).group(1))
        row = ledger.get(case.expected_fact_ids[0]).text
        price = Decimal(re.search(r"unit_price_usd: ([\d.]+)", row).group(1))
        assert case.key_points == [f"total: {price * quantity}"]  # exact decimal maths


def test_no_calculation_cases_without_a_calculation_topic(tmp_path):
    (tmp_path / "parts.csv").write_text(PARTS_CSV, encoding="utf-8")
    ledger, _ = build_ledger_from_folder(tmp_path)
    assert calculation_cases(["price check"], ledger, first_number=1) == []
