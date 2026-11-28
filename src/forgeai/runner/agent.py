"""AgentRunner: loads a genome and answers questions, recording a full trace.

Flow per question:
1. retrieve chunks with the genome's retrieval settings
2. ask the agent model (it may call tools, max N times)
3. verify citations in code and map them to fact IDs
4. return an AgentTrace - never raise, so one bad question cannot stop an exam
"""

import json
import re
import time
from pathlib import Path
from typing import Any

from forgeai.config import Settings
from forgeai.core.llm import LLMClient, LLMError, generate_structured
from forgeai.core.llm.providers import LLMRateLimitError
from forgeai.core.retrieval import Chunk, Embedder, Retriever, format_context, retrieved_fact_ids
from forgeai.core.schemas import AgentGenome, FactLedger, ToolName
from forgeai.core.tools import ToolResult, build_tools, describe_tools_for_prompt
from forgeai.ledger import build_ledger_from_folder
from forgeai.runner.models import AgentAnswer, AgentStep, AgentTrace, ToolCallRecord

_CHUNK_ID_RE = re.compile(r"C-\d{4}")

PROTOCOL_ANSWER_ONLY = (
    "Reply with: answer (your reply text), citations (the chunk ids you used, like C-0003) "
    "and refused (true only when you decline)."
)


def _protocol_with_tools(tools_text: str) -> str:
    return (
        f"You can use these tools:\n{tools_text}\n"
        'To use a tool, reply with action "tool", the tool name and its args (one tool per reply). '
        "Tool results will appear under TOOL RESULTS. "
        'When you can answer, reply with action "answer", plus answer, citations and refused. '
        "Only use a tool when the context alone is not enough."
    )


class AgentRunner:
    def __init__(
        self,
        genome: AgentGenome,
        ledger: FactLedger,
        *,
        llm: LLMClient,
        embedder: Embedder,
        model: str,
        docs_folder: Path | None = None,
        max_tool_calls: int = 3,
        max_retries: int = 2,
    ) -> None:
        self.genome = genome
        self._llm = llm
        self._model = model
        self._max_tool_calls = max_tool_calls
        self._max_retries = max_retries
        self.retriever = Retriever(ledger, genome.retrieval, embedder)
        self._chunks = {chunk.chunk_id: chunk for chunk in self.retriever.chunks}
        self.tools = build_tools(genome.tool_names, docs_folder) if genome.tools else {}
        self.system_prompt = self._build_system_prompt()

    # ---------- public ----------
    def ask(self, question: str) -> AgentTrace:
        tokens_before = self._llm.usage.total_tokens
        start = time.perf_counter()
        results = self.retriever.search(question)
        shown = [result.chunk.chunk_id for result in results]
        tool_calls: list[ToolCallRecord] = []
        base: dict[str, Any] = {
            "question": question,
            "retrieved_chunk_ids": shown,
            "retrieved_fact_ids": sorted(retrieved_fact_ids(results)),
        }

        try:
            final = self._answer(question, format_context(results), tool_calls)
        except LLMRateLimitError:
            raise  # out of provider budget: not the agent's fault, so stop the whole run
        except LLMError as exc:
            return AgentTrace(
                **base, tool_calls=tool_calls, error=str(exc), **self._cost(tokens_before, start)
            )

        # Citations may be in the list OR only in the answer text; collect both, then verify
        found = list(
            dict.fromkeys(_CHUNK_ID_RE.findall(" ".join([*final.citations, final.answer])))
        )
        citations = [chunk_id for chunk_id in found if chunk_id in shown]
        cited_fact_ids = sorted({fid for cid in citations for fid in self._chunks[cid].fact_ids})
        word_limit = self.genome.output_contract.max_answer_words
        return AgentTrace(
            **base,
            answer=final.answer,
            refused=final.refused,
            citations=citations,
            invalid_citations=[chunk_id for chunk_id in found if chunk_id not in shown],
            cited_fact_ids=cited_fact_ids,
            tool_calls=tool_calls,
            over_word_limit=len(final.answer.split()) > word_limit,
            **self._cost(tokens_before, start),
        )

    def chunk(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)

    def describe_source(self, chunk_id: str) -> str:
        chunk = self._chunks.get(chunk_id)
        return f"{chunk_id} ({chunk.doc_name}, {chunk.location})" if chunk else chunk_id

    # ---------- internals ----------
    def _build_system_prompt(self) -> str:
        if self.tools:
            protocol = _protocol_with_tools(describe_tools_for_prompt(self.tools.values()))
        else:
            protocol = PROTOCOL_ANSWER_ONLY
        return f"{self.genome.render_system_prompt()}\n\n## RESPONSE PROTOCOL\n{protocol}"

    def _answer(self, question: str, context: str, tool_calls: list[ToolCallRecord]) -> AgentAnswer:
        schema = AgentStep if self.tools else AgentAnswer
        tool_results: list[str] = []
        for _round in range(self._max_tool_calls + 1):
            reply = generate_structured(
                self._llm,
                system=self.system_prompt,
                user=self._user_message(question, context, tool_results),
                schema=schema,
                model=self._model,
                max_retries=self._max_retries,
            )
            if isinstance(reply, AgentAnswer):
                return reply
            if reply.action == "answer":
                return AgentAnswer(
                    answer=reply.answer or "(empty answer)",
                    citations=reply.citations,
                    refused=reply.refused,
                )
            record = self._run_tool(reply)
            tool_calls.append(record)
            tool_results.append(f"- {record.tool}({json.dumps(record.args)}) -> {record.result}")
        raise LLMError(
            f"Agent kept calling tools after {self._max_tool_calls} calls without answering"
        )

    def _run_tool(self, step: AgentStep) -> ToolCallRecord:
        name = step.tool or ""
        try:
            tool_name = ToolName(name)
        except ValueError:
            result = ToolResult(tool=name, ok=False, error=f"unknown tool '{name}'")
        else:
            tool = self.tools.get(tool_name)
            if tool is None:
                result = ToolResult(
                    tool=name, ok=False, error=f"tool '{name}' is not attached to this agent"
                )
            else:
                result = tool.invoke(step.args)
        return ToolCallRecord(tool=name, args=step.args, ok=result.ok, result=result.as_text())

    @staticmethod
    def _user_message(question: str, context: str, tool_results: list[str]) -> str:
        parts = [
            f"CONTEXT:\n{context or '(no relevant context found)'}",
            f"QUESTION:\n{question}",
        ]
        if tool_results:
            parts.append("TOOL RESULTS:\n" + "\n".join(tool_results))
        return "\n\n".join(parts)

    def _cost(self, tokens_before: int, start: float) -> dict[str, Any]:
        return {
            "tokens": self._llm.usage.total_tokens - tokens_before,
            "latency_s": round(time.perf_counter() - start, 3),
        }


def load_runner(
    agent_path: Path,
    docs_folder: Path,
    *,
    settings: Settings,
    llm: LLMClient,
    embedder: Embedder,
) -> AgentRunner:
    """Load ANY saved genome (agent_v0.json, agent_v2.json, ...) and make it runnable."""
    genome = AgentGenome.load(agent_path)
    ledger, _ = build_ledger_from_folder(docs_folder)
    return AgentRunner(
        genome,
        ledger,
        llm=llm,
        embedder=embedder,
        model=settings.agent_model,
        docs_folder=docs_folder,
        max_retries=settings.llm_max_retries,
    )
