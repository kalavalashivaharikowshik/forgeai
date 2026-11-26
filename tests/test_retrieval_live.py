"""Live test with the real embedding model (downloads ~70 MB the first time).

Run with:  pytest -m live -v -s
"""

import pytest

from forgeai.config import PROJECT_ROOT
from forgeai.core.retrieval import Retriever, get_embedder
from forgeai.core.schemas import RetrievalConfig
from forgeai.ledger import build_ledger_from_folder

pytestmark = pytest.mark.live

SAMPLE_FOLDER = PROJECT_ROOT / "data" / "samples" / "hr_mini"


def test_real_embeddings_understand_meaning_not_just_words():
    ledger, _ = build_ledger_from_folder(SAMPLE_FOLDER)
    config = RetrievalConfig(chunk_size=50, chunk_overlap=0, top_k=1, search_mode="vector")
    retriever = Retriever(ledger, config, get_embedder())

    # No shared keywords: "doctor's note" / "ill" vs "medical certificate" / "sick"
    results = retriever.search("Do I need a doctor's note when I'm ill?")
    print(f"\nTop chunk: {results[0].chunk.chunk_id} -> {results[0].chunk.text}")
    assert "medical certificate" in results[0].chunk.text
