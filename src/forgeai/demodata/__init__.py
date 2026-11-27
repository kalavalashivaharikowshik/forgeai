"""Synthetic demo document sets (key facts decided in code, prose written by the LLM)."""

from pathlib import Path

from forgeai.core.llm import LLMClient
from forgeai.demodata.catalogue import generate_catalogue, write_catalogue
from forgeai.demodata.specs import DEMO_SETS, DemoSet, DocSpec, KeyFact
from forgeai.demodata.writer import (
    DemoDocument,
    DocSection,
    SynthesisRecord,
    SynthesisReport,
    missing_key_facts,
    render_pdf,
    synthesize_document,
    to_latin1,
)


def write_demo_set(
    demo: DemoSet,
    out_root: Path,
    *,
    llm: LLMClient,
    model: str,
    max_retries: int = 2,
) -> list[SynthesisRecord]:
    """Create <out_root>/<name>/brief.txt, docs/ (PDFs + CSV) and synthesis/ (JSON + report)."""
    folder = out_root / demo.name
    docs = folder / "docs"
    synthesis = folder / "synthesis"
    docs.mkdir(parents=True, exist_ok=True)
    synthesis.mkdir(parents=True, exist_ok=True)
    (folder / "brief.txt").write_text(demo.brief + "\n", encoding="utf-8")

    if demo.with_catalogue:
        write_catalogue(generate_catalogue(), docs / "spares_catalogue.csv")

    records: list[SynthesisRecord] = []
    for spec in demo.documents:
        document, record = synthesize_document(
            spec, demo.company, llm=llm, model=model, max_retries=max_retries
        )
        document.save(synthesis / f"{Path(spec.file_name).stem}.json")
        render_pdf(document, docs / spec.file_name)
        records.append(record)
    SynthesisReport(documents=records).save(synthesis / "report.json")
    return records


__all__ = [
    "DEMO_SETS",
    "DemoDocument",
    "DemoSet",
    "DocSection",
    "DocSpec",
    "KeyFact",
    "SynthesisRecord",
    "SynthesisReport",
    "generate_catalogue",
    "missing_key_facts",
    "render_pdf",
    "synthesize_document",
    "to_latin1",
    "write_catalogue",
    "write_demo_set",
]
