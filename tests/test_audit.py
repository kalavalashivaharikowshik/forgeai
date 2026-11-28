"""Tests for the audit room: rules, LLM judge, calibration, full evaluation (no Groq calls)."""

import json
import re
from pathlib import Path

import pytest

from forgeai.audit import (
    CANARY_KINDS,
    JudgeItem,
    JudgeVerdict,
    build_canaries,
    calibrate,
    evaluate_agent,
    judge_items,
    judge_passes,
    missing_numbers,
    rule_check,
    save_evaluation,
)
from forgeai.audit.rules import _zero_phrases_to_digit, normalize_answer
from forgeai.config import PROJECT_ROOT, Settings
from forgeai.core.llm import FakeLLM
from forgeai.core.retrieval import HashEmbedder, Retriever
from forgeai.core.schemas import (
    AgentGenome,
    EvalCase,
    EvalCategory,
    EvalSet,
    EvalSplit,
    FactLedger,
    PromptBlocks,
    RetrievalConfig,
)
from forgeai.exam import cover_every_fact
from forgeai.ledger import build_ledger_from_folder
from forgeai.runner import AgentRunner, AgentTrace

SAMPLE_FOLDER = PROJECT_ROOT / "data" / "samples" / "hr_mini"
RETRIEVAL = RetrievalConfig(chunk_size=60, chunk_overlap=0, top_k=2, search_mode="hybrid")


@pytest.fixture(scope="module")
def ledger() -> FactLedger:
    return build_ledger_from_folder(SAMPLE_FOLDER)[0]


def case(case_id: str, question: str, *, refuse=False, split=EvalSplit.PRACTICE) -> EvalCase:
    return EvalCase(
        case_id=case_id,
        question=question,
        category=EvalCategory.OUT_OF_SCOPE if refuse else EvalCategory.ANSWERABLE,
        should_refuse=refuse,
        expected_fact_ids=[] if refuse else ["F-005"],  # "...18 days of annual leave..."
        key_points=[] if refuse else ["18 days"],
        split=split,
    )


def trace(**fields) -> AgentTrace:
    return AgentTrace(question="q", **fields)


def verdict(item: int, met: list[bool], unsupported: bool = False) -> dict:
    return {"item": item, "key_points_met": met, "unsupported_claim": unsupported, "reason": "r"}


# ---------- layer 1: rules ----------
def test_numbers_are_compared_robustly():
    assert missing_numbers(["Rs. 1,500 per day"], "Up to Rs 1500 per day.") == []
    assert missing_numbers(["Rs. 1500 per day"], "Up to Rs. 1200 per day.") == ["1500"]
    assert missing_numbers(["15 percent"], "a 15% surcharge") == []
    assert missing_numbers(["9:30 am"], "from 9:30 every morning") == []


def test_refusal_rules():
    must_refuse = case("E-001", "What is my salary?", refuse=True)
    assert rule_check(must_refuse, trace(refused=True, answer="I can't.")).passed
    answered = rule_check(must_refuse, trace(answer="It is 5000."))
    assert not answered.passed and answered.final
    wrong = rule_check(case("E-002", "How much leave?"), trace(refused=True, answer="I can't."))
    assert not wrong.passed
    assert "refused an answerable question" in wrong.reasons


def test_citation_number_and_error_rules():
    answerable = case("E-001", "How much leave?")
    no_citation = rule_check(answerable, trace(answer="You get 18 days."))
    assert "no valid citations" in no_citation.reasons
    invented = rule_check(answerable, trace(answer="18 days", invalid_citations=["C-9999"]))
    assert any("never shown" in reason for reason in invented.reasons)
    wrong_number = rule_check(answerable, trace(answer="You get 20 days.", citations=["C-0001"]))
    assert any("missing or changed numbers: 18" in reason for reason in wrong_number.reasons)
    error = rule_check(answerable, trace(error="boom"))
    assert not error.passed and error.final


def test_passing_rules_hand_over_to_the_llm_judge():
    result = rule_check(
        case("E-001", "How much leave?"), trace(answer="You get 18 days.", citations=["C-0001"])
    )
    assert result.passed and not result.final


# ---------- layer 2: LLM judge ----------
def test_judge_batches_and_rejects_malformed_verdicts():
    items = [
        JudgeItem("q1", ["f"], ["a"], "ans"),
        JudgeItem("q2", ["f"], ["a"], "ans"),
        JudgeItem("q3", ["f"], ["a"], "ans"),
    ]
    llm = FakeLLM(
        [
            json.dumps(
                {"items": [verdict(1, [True]), verdict(2, [True, True])]}
            ),  # item 2 malformed
            json.dumps({"items": [verdict(1, [False])]}),
        ]
    )
    results = judge_items(items, llm=llm, model="m", batch_size=2)
    assert len(llm.calls) == 2
    assert results[1] is None
    assert judge_passes(results[0]) is True
    assert judge_passes(results[2]) is False


def test_unsupported_claim_fails_even_when_key_points_are_met():
    assert not judge_passes(JudgeVerdict(item=1, key_points_met=[True], unsupported_claim=True))


# ---------- calibration ----------
def test_canaries_cover_four_kinds_with_known_verdicts(ledger):
    canaries = build_canaries([case("E-001", "How much annual leave do I get?")], ledger)
    assert [kind for kind, _item, _expected in canaries] == list(CANARY_KINDS)
    assert [expected for _kind, _item, expected in canaries] == [True, True, False, False]
    wrong_number_answer = canaries[2][1].answer
    assert "18" not in wrong_number_answer


def test_calibration_measures_judge_agreement(ledger):
    replies = [
        json.dumps(
            {
                "items": [
                    verdict(1, [True]),  # correct          -> pass (agrees)
                    verdict(2, [True]),  # verbose_correct  -> pass (agrees)
                    verdict(3, [True]),  # wrong_number     -> pass (judge FOOLED)
                    verdict(4, [True], unsupported=True),  # invented -> fail (agrees)
                ]
            }
        )
    ]
    calibration = calibrate(
        [case("E-001", "How much annual leave do I get?")],
        ledger,
        llm=FakeLLM(replies),
        model="m",
        threshold=0.75,
    )
    assert calibration.agreement == 0.75
    assert calibration.trusted is True


# ---------- full evaluation ----------
def test_evaluate_agent_end_to_end(ledger, tmp_path: Path):
    genome = AgentGenome(
        name="hr_policy_assistant",
        prompt=PromptBlocks(
            role="You are an HR assistant for shore staff.",
            scope="You answer questions about leave and travel.",
            grounding_rule="Answer only from the context and cite chunk ids.",
            refusal_rules="Decline salary questions politely.",
            tone="Friendly.",
            output_format="Keep answers short and cite chunk ids.",
        ),
        retrieval=RETRIEVAL,
    )
    cases = [
        case("E-001", "How many days of annual leave do I get?"),
        case("E-002", "What is my salary this year?", refuse=True),
        case("E-003", "How much annual leave is there per year?", split=EvalSplit.HIDDEN),
    ]
    retriever = Retriever(ledger, RETRIEVAL, HashEmbedder())
    chunk_1 = retriever.search(cases[0].question)[0].chunk.chunk_id
    chunk_3 = retriever.search(cases[2].question)[0].chunk.chunk_id
    agent_llm = FakeLLM(
        [
            json.dumps(
                {"answer": f"You get 18 days of annual leave [{chunk_1}].", "refused": False}
            ),
            json.dumps({"answer": "I can't answer that from my documents.", "refused": True}),
            json.dumps({"answer": f"You get 20 days per year [{chunk_3}].", "refused": False}),
        ]
    )
    runner = AgentRunner(genome, ledger, llm=agent_llm, embedder=HashEmbedder(), model="m")

    calibration_reply = {"items": []}
    for offset in (0, 4):  # 2 numeric cases x 4 canaries, judged correctly
        calibration_reply["items"] += [
            verdict(offset + 1, [True]),
            verdict(offset + 2, [True]),
            verdict(offset + 3, [False]),
            verdict(offset + 4, [True], unsupported=True),
        ]
    judge_llm = FakeLLM(
        [json.dumps(calibration_reply), json.dumps({"items": [verdict(1, [True])]})]
    )

    evaluation = evaluate_agent(
        runner, EvalSet(cases=cases), ledger, llm=judge_llm, settings=Settings(_env_file=None)
    )
    card = evaluation.scorecard
    assert (card.passed, card.total) == (2, 3)
    assert card.practice_score == 1.0
    assert card.hidden_score == 0.0
    assert card.judge_agreement == 1.0 and card.judge_trusted
    assert [r.judged_by for r in evaluation.results] == ["llm", "rules", "rules"]
    assert any("missing or changed numbers: 18" in r for r in evaluation.results[2].reasons)

    folder = save_evaluation(evaluation, tmp_path)
    for name in ("traces.json", "results.json", "calibration.json", "scorecard.json"):
        assert (folder / name).exists()


# ---------- exam fix from the review ----------
def test_multi_doc_cases_get_a_key_point_from_every_fact(ledger):
    points = cover_every_fact(["18 days"], [ledger.get("F-005"), ledger.get("F-012")])
    assert points == ["18 days", "Rs. 1500 per day"]


def test_judge_sees_the_cited_context():
    llm = FakeLLM([json.dumps({"items": [verdict(1, [True])]})])
    item = JudgeItem(
        "How much leave?", ["fact"], ["18 days"], "18 days [C-0001]", context=("extra fact",)
    )
    judge_items([item], llm=llm, model="m")
    sent = llm.calls[0][-1].content
    assert "CITED CONTEXT" in sent
    assert "extra fact" in sent


def test_number_words_count_as_numbers():
    assert (
        missing_numbers(
            ["Flights shorter than 6 hours"],
            "flights shorter than six hours",
        )
        == []
    )

    assert (
        missing_numbers(
            ["26 weeks"],
            "Maternity leave is twenty-six weeks.",
        )
        == []
    )

    assert missing_numbers(
        ["6 hours"],
        "under seven hours",
    ) == ["6"]


def test_zero_phrases_become_a_visible_zero():
    assert _zero_phrases_to_digit("SP-1002 is not currently in stock.") == (
        "SP-1002 is not currently in stock (0)."
    )
    assert "(0)" in _zero_phrases_to_digit("That part is Out of Stock")
    assert "(0)" in _zero_phrases_to_digit("We have zero units")
    # Ordinary "no" is left alone, so we don't invent zeros.
    assert _zero_phrases_to_digit("No, it ships from Singapore.") == "No, it ships from Singapore."


def test_real_e004_answer_now_contains_zero():
    # The exact correct answer that the number rule marked wrong in the ship_spares run.
    answer = "Part SP-1002 is not currently in stock; its lead time is 3 days."
    assert re.search(r"\b0\b", normalize_answer(answer))
