"""Write one demo document: LLM prose -> verify key facts -> render PDF."""

import re
import unicodedata
from pathlib import Path

from pydantic import Field

from forgeai.core.llm import LLMClient, generate_structured
from forgeai.core.prompts import load_prompt
from forgeai.core.schemas import ForgeModel
from forgeai.demodata.specs import DocSpec, KeyFact

SUMMARY_HEADING = "Key rules summary"


class DocSection(ForgeModel):
    heading: str = Field(min_length=2)
    paragraphs: list[str] = Field(min_length=1)


class DemoDocument(ForgeModel):
    title: str
    sections: list[DocSection] = Field(min_length=2)

    def full_text(self) -> str:
        parts = [self.title]
        for section in self.sections:
            parts.append(section.heading)
            parts.extend(section.paragraphs)
        return "\n".join(parts)


class SynthesisRecord(ForgeModel):
    file_name: str
    words: int
    appended_facts: list[str] = Field(default_factory=list)


class SynthesisReport(ForgeModel):
    documents: list[SynthesisRecord] = Field(default_factory=list)


def _normalize(text: str) -> str:
    """Unify unicode (e.g. narrow no-break spaces), spacing and case before comparing."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).lower()


def missing_key_facts(document: DemoDocument, spec: DocSpec) -> list[KeyFact]:
    text = _normalize(document.full_text())
    return [fact for fact in spec.key_facts if _normalize(fact.check) not in text]


def synthesize_document(
    spec: DocSpec,
    company: str,
    *,
    llm: LLMClient,
    model: str,
    max_retries: int = 2,
) -> tuple[DemoDocument, SynthesisRecord]:
    user = (
        f"SPEC\nCompany: {company}\nTitle: {spec.title}\nPurpose: {spec.purpose}\n"
        f"Section headings (in this order): {'; '.join(spec.sections)}\n"
        "Key facts (include every one exactly):\n"
        + "\n".join(f"- {fact.statement}" for fact in spec.key_facts)
    )
    draft = generate_structured(
        llm,
        system=load_prompt("demo_doc_writer", target_words=spec.target_words),
        user=user,
        schema=DemoDocument,
        model=model,
        max_retries=max_retries,
    )
    document = DemoDocument(title=spec.title, sections=draft.sections)  # our title, always

    missing = missing_key_facts(document, spec)
    if missing:  # distrust: put back every fact the LLM dropped or changed, and record it
        summary = DocSection(heading=SUMMARY_HEADING, paragraphs=[f.statement for f in missing])
        document = DemoDocument(title=spec.title, sections=[*document.sections, summary])

    record = SynthesisRecord(
        file_name=spec.file_name,
        words=len(document.full_text().split()),
        appended_facts=[fact.statement for fact in missing],
    )
    return document, record


_PDF_REPLACEMENTS = {
    "₹": "Rs. ",
    "\u2010": "-",
    "\u2011": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2022": "-",
    "\u2026": "...",
}


def to_latin1(text: str) -> str:
    """The built-in PDF fonts only support Latin-1, so replace fancy characters first."""
    text = unicodedata.normalize("NFKC", text)
    for fancy, plain in _PDF_REPLACEMENTS.items():
        text = text.replace(fancy, plain)
    return text.encode("latin-1", "replace").decode("latin-1")


def render_pdf(document: DemoDocument, path: Path) -> None:
    # fpdf2 is a dev dependency: only needed to (re)build demo data
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    def write(text: str, height: float) -> None:
        pdf.multi_cell(0, height, to_latin1(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    write(document.title, 9)
    pdf.ln(3)
    for section in document.sections:
        pdf.set_font("Helvetica", "B", 12)
        write(section.heading, 7)
        pdf.set_font("Helvetica", "", 11)
        for paragraph in section.paragraphs:
            write(paragraph, 6)
            pdf.ln(1)
        pdf.ln(2)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(path))
