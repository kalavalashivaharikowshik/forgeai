"""Fact ledger: documents in, numbered facts out.

Usage:
    from forgeai.ledger import build_ledger_from_folder
    ledger, load_result = build_ledger_from_folder(Path("data/samples/hr_mini"))
"""

from pathlib import Path

from forgeai.core.schemas import FactLedger
from forgeai.ledger.facts import build_ledger, facts_per_document, split_into_statements
from forgeai.ledger.loaders import Document, LoadResult, Section, load_file, load_folder


def build_ledger_from_folder(folder: Path) -> tuple[FactLedger, LoadResult]:
    """Load a folder and build its fact ledger in one step."""
    load_result = load_folder(folder)
    return build_ledger(load_result.documents), load_result


__all__ = [
    "Document",
    "LoadResult",
    "Section",
    "build_ledger",
    "build_ledger_from_folder",
    "facts_per_document",
    "load_file",
    "load_folder",
    "split_into_statements",
]
