"""Manual check tool.

Usage:
    python -m forgeai.core.retrieval data/samples/hr_mini "How many sick days do I get?"
    python -m forgeai.core.retrieval data/samples/hr_mini "taxi limit" --mode keyword --top-k 1
"""

import argparse
import sys
from pathlib import Path

from forgeai.core.retrieval import Retriever, get_embedder
from forgeai.core.schemas import RetrievalConfig
from forgeai.ledger import build_ledger_from_folder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search a document folder.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=150)
    parser.add_argument("--mode", choices=["keyword", "vector", "hybrid"], default="hybrid")
    args = parser.parse_args(argv)

    ledger, _ = build_ledger_from_folder(args.folder)
    config = RetrievalConfig(
        chunk_size=args.chunk_size,
        chunk_overlap=min(30, args.chunk_size // 5),
        top_k=args.top_k,
        search_mode=args.mode,
    )
    retriever = Retriever(ledger, config, get_embedder())

    print(f"Chunks: {len(retriever.chunks)} | mode={config.search_mode} | top_k={config.top_k}")
    for rank, result in enumerate(retriever.search(args.query), start=1):
        chunk = result.chunk
        print(
            f"\n#{rank} {chunk.chunk_id} [{chunk.doc_name}] "
            f"score={result.score:.3f} facts={', '.join(chunk.fact_ids)}"
        )
        print(chunk.text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
