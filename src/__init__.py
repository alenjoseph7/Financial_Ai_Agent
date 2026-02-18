"""
Financial AI Agent - RAG over financial documents with ChromaDB and LangChain.
"""

from src.config import (
    GROQ_API_KEY,
    DATA_DIR,
    RAW_DOCS_DIR,
    PROCESSED_DIR,
    CHROMA_PERSIST_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
    CHROMA_COLLECTION_NAME,
    DEFAULT_TOP_K,
)

__all__ = [
    "GROQ_API_KEY",
    "DATA_DIR",
    "RAW_DOCS_DIR",
    "PROCESSED_DIR",
    "CHROMA_PERSIST_DIR",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "EMBEDDING_MODEL",
    "CHROMA_COLLECTION_NAME",
    "DEFAULT_TOP_K",
]
