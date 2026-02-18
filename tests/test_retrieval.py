"""
Tests for document retrieval and vector store.
"""

import pytest
from pathlib import Path

from src.config import RAW_DOCS_DIR
from src.document_loader import load_pdf_documents, chunk_documents, get_text_splitter
from src.vector_store import VectorStore
from langchain.schema import Document


def test_text_splitter():
    splitter = get_text_splitter(chunk_size=100, chunk_overlap=20)
    docs = [Document(page_content="Hello world. " * 50, metadata={"source": "test.pdf", "page": 1})]
    chunks = splitter.split_documents(docs)
    assert len(chunks) >= 1
    assert all(hasattr(c, "metadata") for c in chunks)


def test_chunk_documents_preserves_metadata():
    docs = [
        Document(page_content="Revenue was high.", metadata={"source": "a.pdf", "page": 1, "company": "Apple"}),
    ]
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=50)
    assert len(chunks) >= 1
    assert chunks[0].metadata.get("company") == "Apple"


def test_vector_store_query_empty():
    store = VectorStore()
    # Query on empty store may return [] or raise; we expect no crash
    results = store.query("What was revenue?")
    assert isinstance(results, list)


def test_vector_store_index_and_query():
    chunks = [
        Document(page_content="Apple reported revenue of $100 billion in 2024.", metadata={"source": "apple.pdf", "page": 1, "company": "Apple"}),
    ]
    store = VectorStore(collection_name="financial_documents_test")
    store.index_chunks(chunks, collection_name="financial_documents_test", clear_existing=True)
    results = store.query("What was Apple's revenue in 2024?", top_k=1)
    assert len(results) >= 1
    assert "100" in results[0].page_content or "revenue" in results[0].page_content.lower()
