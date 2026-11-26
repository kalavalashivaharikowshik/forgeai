"""Load documents from a folder into one simple, uniform structure.

Every file type (PDF, TXT, MD, CSV) becomes a Document made of Sections,
and each Section remembers WHERE it came from (page, paragraph, heading, row).
"""

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class Section:
    """A piece of a document plus a human-readable location."""

    location: str  # e.g. "page 2", "paragraph 3", "section: Sick leave", "row 5"
    text: str
    heading: str = ""  # nearest Markdown heading, used as the fact's topic


@dataclass
class Document:
    name: str
    doc_type: str  # "pdf", "txt", "md" or "csv"
    sections: list[Section] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not any(section.text.strip() for section in self.sections)


@dataclass
class LoadResult:
    documents: list[Document]
    skipped: list[str]  # human-readable reasons, shown in the final report


def load_folder(folder: Path) -> LoadResult:
    """Load every supported file in a folder (sorted, so the order never changes)."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Document folder not found: {folder}")

    documents: list[Document] = []
    skipped: list[str] = []
    for path in sorted(folder.iterdir()):
        if path.is_dir() or path.name.startswith("."):
            continue
        extension = path.suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            skipped.append(f"{path.name}: unsupported file type '{extension}'")
            continue
        try:
            document = load_file(path)
        except Exception as exc:  # one broken file must not stop the whole run
            skipped.append(f"{path.name}: could not be read ({exc})")
            continue
        if document.is_empty:
            skipped.append(f"{path.name}: no extractable text (scanned PDF or empty file?)")
            continue
        documents.append(document)
    return LoadResult(documents=documents, skipped=skipped)


def load_file(path: Path) -> Document:
    """Load one file, choosing the right reader by its extension."""
    extension = path.suffix.lower()
    if extension == ".pdf":
        return _load_pdf(path)
    if extension == ".csv":
        return _load_csv(path)
    if extension == ".md":
        return _load_markdown(path)
    if extension == ".txt":
        return _load_text(path)
    raise ValueError(f"Unsupported file type: {extension}")


def _read_text(path: Path) -> str:
    """Read a text file. 'utf-8-sig' also removes the hidden BOM that Notepad adds."""
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def _load_pdf(path: Path) -> Document:
    reader = PdfReader(path)
    sections = [
        Section(location=f"page {number}", text=page.extract_text() or "")
        for number, page in enumerate(reader.pages, start=1)
    ]
    return Document(name=path.name, doc_type="pdf", sections=sections)


def _load_text(path: Path) -> Document:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", _read_text(path)) if p.strip()]
    sections = [
        Section(location=f"paragraph {number}", text=paragraph)
        for number, paragraph in enumerate(paragraphs, start=1)
    ]
    return Document(name=path.name, doc_type="txt", sections=sections)


def _load_markdown(path: Path) -> Document:
    sections: list[Section] = []
    heading = ""
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            location = f"section: {heading}" if heading else "intro"
            sections.append(Section(location=location, text=text, heading=heading))
        buffer.clear()

    for line in _read_text(path).splitlines():
        match = _HEADING_RE.match(line.strip())
        if match:
            flush()
            heading = match.group(2).strip()
        else:
            buffer.append(line)
    flush()
    return Document(name=path.name, doc_type="md", sections=sections)


def _load_csv(path: Path) -> Document:
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    sections: list[Section] = []
    for number, row in enumerate(rows, start=1):  # row 1 = first data row
        parts = [
            f"{key.strip()}: {value.strip()}"
            for key, value in row.items()
            if key and isinstance(value, str) and value.strip()
        ]
        if parts:
            sections.append(Section(location=f"row {number}", text="; ".join(parts)))
    return Document(name=path.name, doc_type="csv", sections=sections)
