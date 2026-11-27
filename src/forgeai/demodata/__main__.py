"""Build the demo document sets.

Usage:
    python -m forgeai.demodata                 (both sets, into data/demos)
    python -m forgeai.demodata --only hr_policy
"""

import argparse
import sys
from pathlib import Path

from forgeai.config import get_settings
from forgeai.core.llm import get_llm
from forgeai.demodata import DEMO_SETS, write_demo_set
from forgeai.ledger import build_ledger_from_folder


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Build ForgeAI demo document sets.")
    parser.add_argument("--out", type=Path, default=settings.data_dir / "demos")
    parser.add_argument("--only", choices=sorted(DEMO_SETS), default=None)
    args = parser.parse_args(argv)

    llm = get_llm(settings)
    for name, demo in DEMO_SETS.items():
        if args.only and name != args.only:
            continue
        print(f"\n== {name} ==")
        records = write_demo_set(
            demo,
            args.out,
            llm=llm,
            model=settings.factory_model,
            max_retries=settings.llm_max_retries,
        )
        for record in records:
            print(
                f"  {record.file_name}: {record.words} words, "
                f"key facts appended by code: {len(record.appended_facts)}"
            )
        ledger, load_result = build_ledger_from_folder(args.out / name / "docs")
        print(f"  ledger: {len(ledger.facts)} facts from {len(load_result.documents)} documents")
        for reason in load_result.skipped:
            print(f"  skipped -> {reason}")

    print(f"\nLLM usage: calls={llm.usage.calls} tokens={llm.usage.total_tokens}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
