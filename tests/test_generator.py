"""Tests for the agent generator (FakeLLM only, no Groq calls)."""

import json
from pathlib import Path

import pytest

from forgeai.builder.generator import (
    GROUNDING_RULE,
    GenomeDraft,
    ToolProposal,
    assemble_genome,
    choose_retrieval,
    ensure_mentions,
    generate_agent,
    output_format_block,
    save_generation,
    verify_tools,
)
from forgeai.builder.models import GroundingReport, TopicGrounding
from forgeai.config import PROJECT_ROOT, Settings
from forgeai.core.llm import FakeLLM
from forgeai.core.schemas import (
    FactLedger,
    GapFlag,
    OutputContract,
    Requirements,
    RetrievalConfig,
    ToolName,
)
from forgeai.ledger import build_ledger_from_folder

SAMPLE_FOLDER = PROJECT_ROOT / "data" / "samples" / "hr_mini"
ALL_TOOLS = list(ToolName)


@pytest.fixture(scope="module")
def ledger() -> FactLedger:
    return build_ledger_from_folder(SAMPLE_FOLDER)[0]


def make_requirements(**overrides) -> Requirements:
    data = {
        "agent_name": "hr_policy_assistant",
        "scope": "Answers HR policy questions for shore staff.",
        "audience": "Shore staff",
        "tone": "Friendly",
        "must_answer_topics": ["sick leave", "holiday calendar"],
        "must_refuse_topics": ["salary details"],
        "gaps": [GapFlag(topic="salary details", reason="No salary information.")],
    }
    data.update(overrides)
    return Requirements(**data)


GROUNDING = GroundingReport(
    topics=[
        TopicGrounding(
            topic="sick leave", supported=True, fact_ids=["F-008", "F-009"], reason="ok"
        ),
        TopicGrounding(
            topic="holiday calendar", supported=True, fact_ids=["F-001", "F-002"], reason="ok"
        ),
        TopicGrounding(topic="salary details", supported=False, reason="none"),
    ]
)


def verify(proposals, available=ALL_TOOLS, requirements=None, ledger=None):
    return verify_tools(
        proposals,
        available=available,
        requirements=requirements or make_requirements(),
        grounding=GROUNDING,
        ledger=ledger,
    )


def proposal(name: str, topic: str = "sick leave") -> ToolProposal:
    return ToolProposal(name=name, topic=topic, justification="Needed for this topic.")


# ---------- deterministic parts ----------
def test_choose_retrieval_uses_document_statistics(ledger):
    config = choose_retrieval(ledger)
    assert 60 <= config.chunk_size <= 200
    assert config.chunk_overlap < config.chunk_size
    assert config.search_mode == "hybrid"


def test_choose_retrieval_empty_ledger_uses_defaults():
    assert choose_retrieval(FactLedger()) == RetrievalConfig()


def test_output_format_follows_the_contract():
    text = output_format_block(OutputContract(max_answer_words=80, refusal_message="Sorry, no."))
    assert "under 80 words" in text
    assert '"Sorry, no."' in text


def test_ensure_mentions_appends_only_missing_topics():
    text = "Helps with sick leave."
    assert ensure_mentions(text, ["sick leave"], "Topics") == text
    assert ensure_mentions(text, ["sick leave", "travel"], "Topics") == f"{text} Topics: travel."


# ---------- tool verification ----------
def test_valid_tool_linked_to_must_answer_topic_is_accepted(ledger):
    tools, decisions = verify([proposal("current_date", "holiday calendar")], ledger=ledger)
    assert [tool.name for tool in tools] == [ToolName.CURRENT_DATE]
    assert decisions[0].accepted is True


def test_unknown_tool_is_rejected(ledger):
    tools, decisions = verify([proposal("send_email")], ledger=ledger)
    assert tools == []
    assert "not in the tool registry" in decisions[0].reason


def test_weather_is_rejected_for_an_hr_agent(ledger):
    tools, decisions = verify([proposal("weather")], ledger=ledger)
    assert tools == []
    assert "never ask for live weather" in decisions[0].reason


def test_weather_is_accepted_when_requirements_need_it(ledger):
    requirements = make_requirements(must_answer_topics=["weather forecast"], gaps=[])
    tools, _ = verify(
        [proposal("weather", "weather forecast")], requirements=requirements, ledger=ledger
    )
    assert [tool.name for tool in tools] == [ToolName.WEATHER]


def test_tool_linked_to_unknown_topic_is_rejected(ledger):
    _, decisions = verify([proposal("calculator", "general help")], ledger=ledger)
    assert "not a must-answer topic" in decisions[0].reason


def test_duplicate_tool_is_rejected(ledger):
    tools, decisions = verify(
        [proposal("calculator"), proposal("calculator", "holiday calendar")], ledger=ledger
    )
    assert len(tools) == 1
    assert decisions[1].reason == "duplicate proposal"


def test_csv_lookup_needs_a_csv_backed_topic(ledger):
    rejected, decisions = verify([proposal("csv_lookup", "sick leave")], ledger=ledger)
    assert rejected == []
    assert "not backed by any CSV" in decisions[0].reason
    accepted, _ = verify([proposal("csv_lookup", "holiday calendar")], ledger=ledger)
    assert [tool.name for tool in accepted] == [ToolName.CSV_LOOKUP]


def test_tool_linked_to_several_topics_is_checked_per_topic(ledger):
    tools, decisions = verify(
        [proposal("csv_lookup", "sick leave, holiday calendar")], ledger=ledger
    )
    assert [tool.name for tool in tools] == [ToolName.CSV_LOOKUP]
    assert decisions[0].topic == "sick leave, holiday calendar"
    assert "holiday calendar" in tools[0].justification


def test_several_topics_none_valid_is_rejected(ledger):
    tools, decisions = verify([proposal("calculator", "general help; misc")], ledger=ledger)
    assert tools == []
    assert "not a must-answer topic" in decisions[0].reason


def test_tool_not_available_for_folder_is_rejected(ledger):
    no_csv = [name for name in ToolName if name != ToolName.CSV_LOOKUP]
    _, decisions = verify(
        [proposal("csv_lookup", "holiday calendar")], available=no_csv, ledger=ledger
    )
    assert decisions[0].reason == "not available for these documents"


# ---------- assembly ----------
def test_assemble_genome_enforces_code_owned_parts():
    draft = GenomeDraft(
        role="You are an HR assistant for shore staff.",
        scope="You help with sick leave questions.",
        tone="Friendly and clear.",
        refusal_rules="Decline anything outside HR policy politely.",
    )
    genome = assemble_genome(make_requirements(), draft, [], RetrievalConfig())
    assert genome.version == 0
    assert genome.prompt.grounding_rule == GROUNDING_RULE
    assert "holiday calendar" in genome.prompt.scope  # appended by code
    assert "salary details" in genome.prompt.refusal_rules  # appended by code
    assert "## GROUNDING RULE" in genome.render_system_prompt()


# ---------- end to end ----------
def test_generate_agent_end_to_end(ledger, tmp_path: Path):
    draft = {
        "role": "You are the HR policy assistant for shore staff.",
        "scope": "You answer questions about sick leave and the holiday calendar.",
        "tone": "Friendly and professional.",
        "refusal_rules": "Politely decline salary details and suggest contacting HR.",
        "tools": [
            {"name": "weather", "topic": "holiday calendar", "justification": "Just in case."},
            {
                "name": "current_date",
                "topic": "holiday calendar",
                "justification": "Upcoming holidays.",
            },
        ],
    }
    llm = FakeLLM([json.dumps(draft)])
    result = generate_agent(
        make_requirements(),
        GROUNDING,
        ledger,
        SAMPLE_FOLDER,
        llm=llm,
        settings=Settings(_env_file=None),
    )
    assert result.genome.tool_names == [ToolName.CURRENT_DATE]
    assert [d.accepted for d in result.report.tool_decisions] == [False, True]
    assert any("salary details" in warning for warning in result.report.warnings)

    save_generation(result, tmp_path)
    assert (tmp_path / "agent_v0.json").exists()
    assert (tmp_path / "generation_report.json").exists()


def test_grounding_rule_asks_to_list_all_matching_records():
    from forgeai.builder.generator import GROUNDING_RULE

    assert "list each matching record" in GROUNDING_RULE
