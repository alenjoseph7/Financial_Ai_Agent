"""
One-off script: load PDFs from data/raw, chunk, index into ChromaDB, then run a test query.
Usage: python scripts/index_and_query.py
"""

import sys
from pathlib import Path

# Ensure project root is on path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.document_loader import load_and_chunk_documents
from src.vector_store import VectorStore, run_test_query


def main():
    print("Loading and chunking documents from data/raw/ ...")
    chunks = load_and_chunk_documents()
    if not chunks:
        print("No PDFs found in data/raw/. Add 10-K/10-Q PDFs there and run again.")
        return
    print(f"Got {len(chunks)} chunks.")

    print("Indexing into ChromaDB...")
    store = VectorStore()
    n = store.index_chunks(chunks, clear_existing=True)
    print(f"Indexed {n} chunks.")

    print("\nTest query: 'What was Apple's revenue in 2024?'")
    results = run_test_query("What was Apple's revenue in 2024?", top_k=3)
    for i, doc in enumerate(results, 1):
        print(f"\n--- Result {i} ---")
        print(doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content)
    print("\nDone.")


if __name__ == "__main__":
    main()
