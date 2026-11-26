"""Manual check tool.

Usage:
    python -m forgeai.ledger data/samples/hr_mini
    python -m forgeai.ledger data/samples/hr_mini --out runs/test_ledger.json --show 10
"""

import argparse
import sys
from pathlib import Path

from forgeai.ledger import build_ledger_from_folder, facts_per_document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a fact ledger from a document folder.")
    parser.add_argument("folder", type=Path, help="Folder containing the documents")
    parser.add_argument("--out", type=Path, default=None, help="Save the ledger as JSON here")
    parser.add_argument("--show", type=int, default=5, help="How many facts to print")
    args = parser.parse_args(argv)

    ledger, load_result = build_ledger_from_folder(args.folder)

    print(f"Loaded {len(load_result.documents)} document(s), skipped {len(load_result.skipped)}")
    for reason in load_result.skipped:
        print(f"  skipped -> {reason}")
    print(f"Facts: {len(ledger.facts)}")
    for document_name, count in facts_per_document(ledger).items():
        print(f"  {document_name}: {count}")
    for fact in ledger.facts[: args.show]:
        print(f"  {fact.fact_id} [{fact.source_doc}, {fact.location}] {fact.text}")

    if args.out:
        ledger.save(args.out)
        print(f"Saved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
