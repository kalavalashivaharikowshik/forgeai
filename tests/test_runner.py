"""Tests for the agent runner (FakeLLM + HashEmbedder, no Groq calls)."""

import json
from pathlib import Path

import pytest

from forgeai.config import PROJECT_ROOT, Settings
from forgeai.core.llm import FakeLLM
from forgeai.core.retrieval import HashEmbedder, Retriever
from forgeai.core.schemas import (
    AgentGenome,
    FactLedger,
    OutputContract,
    PromptBlocks,
    RetrievalConfig,
    ToolName,
    ToolSpec,
)
from forgeai.ledger import build_ledger_from_folder
from forgeai.runner import AgentRunner, load_runner

SAMPLE_FOLDER = PROJECT_ROOT / "data" / "samples" / "hr_mini"
RETRIEVAL = RetrievalConfig(chunk_size=60, chunk_overlap=0, top_k=2, search_mode="hybrid")
QUESTION = "How many sick leave days do I get?"


@pytest.fixture(scope="module")
def ledger() -> FactLedger:
    return build_ledger_from_folder(SAMPLE_FOLDER)[0]


def make_genome(tools: list[ToolName] | None = None, max_words: int = 150) -> AgentGenome:
    return AgentGenome(
        name="hr_policy_assistant",
        prompt=PromptBlocks(
            role="You are an HR assistant for shore staff.",
            scope="You answer questions about sick leave and travel.",
            grounding_rule="Answer only from the context and cite chunk ids.",
            refusal_rules="Decline salary questions politely.",
            tone="Friendly.",
            output_format="Keep answers short and cite chunk ids.",
        ),
        retrieval=RETRIEVAL,
        tools=[ToolSpec(name=t, justification="Needed for a topic.") for t in tools or []],
        output_contract=OutputContract(max_answer_words=max_words),
    )


def make_runner(ledger, replies: list[str], **genome_kwargs) -> tuple[AgentRunner, FakeLLM]:
    llm = FakeLLM(replies)
    runner = AgentRunner(
        make_genome(**genome_kwargs),
        ledger,
        llm=llm,
        embedder=HashEmbedder(),
        model="m",
        docs_folder=SAMPLE_FOLDER,
        max_tool_calls=2,
    )
    return runner, llm


def top_chunk(ledger, question: str = QUESTION) -> str:
    """The first chunk the runner will retrieve (same settings = same result)."""
    return Retriever(ledger, RETRIEVAL, HashEmbedder()).search(question)[0].chunk.chunk_id


def answer(text: str, citations=None, refused=False) -> str:
    return json.dumps({"answer": text, "citations": citations or [], "refused": refused})


# ---------- answers and citations ----------
def test_answer_with_valid_citation_is_traced(ledger):
    chunk = top_chunk(ledger)
    runner, _ = make_runner(ledger, [answer("You get 12 days of sick leave.", [chunk])])
    trace = runner.ask(QUESTION)
    assert trace.ok
    assert trace.citations == [chunk]
    assert trace.cited_fact_ids
    assert set(trace.cited_fact_ids) <= set(trace.retrieved_fact_ids)


def test_citation_that_was_never_shown_is_flagged(ledger):
    runner, _ = make_runner(ledger, [answer("You get 12 days.", ["C-9999"])])
    trace = runner.ask(QUESTION)
    assert trace.citations == []
    assert trace.invalid_citations == ["C-9999"]


def test_citations_inside_the_answer_text_are_found(ledger):
    chunk = top_chunk(ledger)
    runner, _ = make_runner(ledger, [answer(f"You get 12 days [{chunk}].")])
    assert runner.ask(QUESTION).citations == [chunk]


def test_refusal_is_recorded(ledger):
    runner, _ = make_runner(
        ledger, [answer("I can't answer that from my documents.", refused=True)]
    )
    trace = runner.ask("What is my salary?")
    assert trace.refused is True
    assert trace.citations == []


def test_llm_failure_becomes_an_error_trace_not_a_crash(ledger):
    runner, _ = make_runner(ledger, ["nope", "still nope", "never"])
    trace = runner.ask(QUESTION)
    assert not trace.ok
    assert "AgentAnswer" in trace.error


def test_long_answer_is_flagged(ledger):
    runner, _ = make_runner(ledger, [answer("word " * 30)], max_words=20)
    assert runner.ask(QUESTION).over_word_limit is True


# ---------- tools ----------
def test_tool_result_is_fed_back_to_the_agent(ledger):
    replies = [
        json.dumps({"action": "tool", "tool": "calculator", "args": {"expression": "12 + 8"}}),
        json.dumps({"action": "answer", "answer": "You have 20 days in total.", "refused": False}),
    ]
    runner, llm = make_runner(ledger, replies, tools=[ToolName.CALCULATOR])
    trace = runner.ask("How many sick and casual days in total?")
    assert trace.answer == "You have 20 days in total."
    assert trace.tool_calls[0].ok
    assert "12 + 8 = 20" in trace.tool_calls[0].result
    assert "TOOL RESULTS" in llm.calls[1][-1].content


def test_tool_not_attached_is_reported_and_agent_continues(ledger):
    replies = [
        json.dumps({"action": "tool", "tool": "weather", "args": {"city": "Chennai"}}),
        json.dumps({"action": "answer", "answer": "I can only help with HR policy."}),
    ]
    runner, _ = make_runner(ledger, replies, tools=[ToolName.CALCULATOR])
    trace = runner.ask("What's the weather?")
    assert trace.tool_calls[0].ok is False
    assert "not attached" in trace.tool_calls[0].result
    assert trace.ok


def test_endless_tool_calls_are_stopped(ledger):
    tool_step = json.dumps({"action": "tool", "tool": "calculator", "args": {"expression": "1+1"}})
    runner, _ = make_runner(ledger, [tool_step] * 3, tools=[ToolName.CALCULATOR])
    trace = runner.ask("Loop forever")
    assert "kept calling tools" in trace.error
    assert len(trace.tool_calls) == 3


# ---------- prompt and loading ----------
def test_system_prompt_includes_the_right_protocol(ledger):
    plain, _ = make_runner(ledger, [])
    assert "## RESPONSE PROTOCOL" in plain.system_prompt
    assert "You can use these tools" not in plain.system_prompt
    with_tools, _ = make_runner(ledger, [], tools=[ToolName.CALCULATOR])
    assert "- calculator(expression)" in with_tools.system_prompt


def test_load_runner_works_with_any_saved_genome(ledger, tmp_path: Path):
    path = tmp_path / "agent_v7.json"
    make_genome().save(path)
    runner = load_runner(
        path,
        SAMPLE_FOLDER,
        settings=Settings(_env_file=None),
        llm=FakeLLM([answer("Hello.")]),
        embedder=HashEmbedder(),
    )
    assert runner.genome.name == "hr_policy_assistant"
    assert runner.ask("Hi").answer == "Hello."
