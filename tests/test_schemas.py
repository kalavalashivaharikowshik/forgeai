"""Tests for ForgeAI data models."""

import pytest
from pydantic import ValidationError

from forgeai.core.schemas import (
    AgentGenome,
    EvalCase,
    EvalCategory,
    EvalSet,
    EvalSplit,
    Fact,
    FactLedger,
    GapFlag,
    PromptBlocks,
    Requirements,
    RetrievalConfig,
    ToolName,
    ToolSpec,
)


# ---------- helpers ----------
def make_prompt() -> PromptBlocks:
    return PromptBlocks(
        role="You are an HR assistant for shore staff.",
        scope="Answer questions about leave, travel and conduct.",
        grounding_rule="Answer only from the provided context.",
        refusal_rules="Refuse anything outside HR policy for shore staff.",
        tone="Friendly and professional.",
        output_format="Short answer followed by the source document names.",
    )


def make_requirements(**overrides) -> Requirements:
    data = {
        "agent_name": "hr_assistant",
        "scope": "HR policy questions for shore staff",
        "audience": "Shore staff",
        "tone": "Friendly",
        "must_answer_topics": ["leave", "travel"],
    }
    data.update(overrides)
    return Requirements(**data)


# ---------- Fact ledger ----------
def test_fact_accepts_valid_id():
    fact = Fact(fact_id="F-001", text="Sick leave is 12 days per year.", source_doc="leave.pdf")
    assert fact.fact_id == "F-001"


def test_fact_rejects_bad_id():
    with pytest.raises(ValidationError):
        Fact(fact_id="fact1", text="Sick leave is 12 days.", source_doc="leave.pdf")


def test_fact_strips_whitespace():
    fact = Fact(fact_id="F-002", text="  Casual leave is 8 days.  ", source_doc="leave.pdf")
    assert fact.text == "Casual leave is 8 days."


def test_fact_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        Fact(fact_id="F-003", text="Some fact.", source_doc="a.pdf", confidence=0.9)


def test_ledger_rejects_duplicate_ids():
    fact = Fact(fact_id="F-001", text="Sick leave is 12 days.", source_doc="leave.pdf")
    with pytest.raises(ValidationError, match="Duplicate"):
        FactLedger(facts=[fact, fact])


def test_ledger_lookup_and_sources():
    ledger = FactLedger(
        facts=[
            Fact(fact_id="F-001", text="Sick leave is 12 days.", source_doc="leave.pdf"),
            Fact(fact_id="F-002", text="Taxi claims need receipts.", source_doc="travel.pdf"),
        ]
    )
    assert ledger.get("F-002").source_doc == "travel.pdf"
    assert ledger.get("F-999") is None
    assert ledger.source_docs == {"leave.pdf", "travel.pdf"}


# ---------- Requirements ----------
def test_requirements_rejects_topic_in_both_lists():
    with pytest.raises(ValidationError, match="both"):
        make_requirements(must_answer_topics=["Leave"], must_refuse_topics=["leave"])


def test_requirements_with_gap_is_not_fully_groundable():
    req = make_requirements(gaps=[GapFlag(topic="salary", reason="No salary document given")])
    assert req.is_fully_groundable is False
    assert make_requirements().is_fully_groundable is True


# ---------- Agent genome ----------
def test_retrieval_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValidationError):
        RetrievalConfig(chunk_size=200, chunk_overlap=200)


def test_tool_spec_rejects_unknown_tool():
    with pytest.raises(ValidationError):
        ToolSpec(name="send_email", justification="Not a real tool in our registry.")


def test_genome_rejects_duplicate_tools():
    tool = ToolSpec(name=ToolName.CURRENT_DATE, justification="Needed to count leave days left.")
    with pytest.raises(ValidationError):
        AgentGenome(name="hr_assistant", prompt=make_prompt(), tools=[tool, tool])


def test_render_system_prompt_has_all_blocks_in_order():
    genome = AgentGenome(name="hr_assistant", prompt=make_prompt())
    text = genome.render_system_prompt()
    headers = [
        "## ROLE",
        "## SCOPE",
        "## GROUNDING RULE",
        "## REFUSAL RULES",
        "## TONE",
        "## OUTPUT FORMAT",
    ]
    positions = [text.index(header) for header in headers]
    assert positions == sorted(positions)


def test_genome_save_and_load_round_trip(tmp_path):
    genome = AgentGenome(
        name="hr_assistant",
        prompt=make_prompt(),
        tools=[ToolSpec(name=ToolName.CURRENT_DATE, justification="Needed to count leave days.")],
    )
    path = tmp_path / "agent.json"
    genome.save(path)
    loaded = AgentGenome.load(path)
    assert loaded == genome
    assert loaded.tool_names == [ToolName.CURRENT_DATE]


# ---------- Evals ----------
def test_answerable_case_needs_facts():
    with pytest.raises(ValidationError, match="at least one"):
        EvalCase(
            case_id="E-001",
            question="How many sick days do I get?",
            category=EvalCategory.ANSWERABLE,
            should_refuse=False,
        )


def test_out_of_scope_case_must_refuse():
    with pytest.raises(ValidationError, match="should_refuse"):
        EvalCase(
            case_id="E-002",
            question="What is the weather in Mumbai?",
            category=EvalCategory.OUT_OF_SCOPE,
            should_refuse=False,
        )


def test_multi_doc_case_needs_two_sources():
    with pytest.raises(ValidationError, match="two"):
        EvalCase(
            case_id="E-003",
            question="Can I claim a taxi while on leave?",
            category=EvalCategory.MULTI_DOC,
            should_refuse=False,
            expected_fact_ids=["F-001", "F-002"],
            expected_sources=["leave.pdf"],
        )


def test_eval_set_splits_practice_and_hidden():
    eval_set = EvalSet(
        cases=[
            EvalCase(
                case_id="E-001",
                question="How many sick days do I get?",
                category=EvalCategory.ANSWERABLE,
                should_refuse=False,
                expected_fact_ids=["F-001"],
                expected_sources=["leave.pdf"],
                split=EvalSplit.PRACTICE,
            ),
            EvalCase(
                case_id="E-002",
                question="What is the weather in Mumbai?",
                category=EvalCategory.OUT_OF_SCOPE,
                should_refuse=True,
                split=EvalSplit.HIDDEN,
            ),
        ]
    )
    assert [case.case_id for case in eval_set.practice] == ["E-001"]
    assert [case.case_id for case in eval_set.hidden] == ["E-002"]
