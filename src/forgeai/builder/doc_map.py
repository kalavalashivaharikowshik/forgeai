"""A short, deterministic summary of the documents, used inside prompts.

Sending every fact would waste tokens; a map with sections and a few samples
gives the LLM enough context to ask good questions.
"""

from forgeai.core.schemas import Fact, FactLedger


def build_doc_map(ledger: FactLedger, samples_per_doc: int = 2, max_chars: int = 140) -> str:
    facts_by_doc: dict[str, list[Fact]] = {}
    for fact in ledger.facts:
        facts_by_doc.setdefault(fact.source_doc, []).append(fact)

    lines: list[str] = []
    for doc_name, facts in facts_by_doc.items():
        sections = list(dict.fromkeys(fact.topic for fact in facts if fact.topic))
        line = f"- {doc_name}: {len(facts)} facts"
        if sections:
            line += f"; sections: {', '.join(sections)}"
        lines.append(line)
        for fact in facts[:samples_per_doc]:
            text = fact.text if len(fact.text) <= max_chars else fact.text[: max_chars - 3] + "..."
            lines.append(f'    e.g. "{text}"')
    return "\n".join(lines) if lines else "(no documents)"
