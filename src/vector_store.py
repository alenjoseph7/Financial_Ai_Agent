"""
ChromaDB vector store for the Financial AI Agent.
Uses persistent local storage and sentence-transformers/all-MiniLM-L6-v2
for embeddings. Index document chunks and run similarity search for RAG.
"""

from pathlib import Path
from typing import List, Optional, Dict, Any

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain.schema import Document

from src.config import (
    CHROMA_PERSIST_DIR,
    EMBEDDING_MODEL,
    CHROMA_COLLECTION_NAME,
    DEFAULT_TOP_K,
)


# ---------------------------------------------------------------------------
# Embedding function for ChromaDB
# ---------------------------------------------------------------------------
class LocalEmbeddingFunction:
    """
    Wraps sentence-transformers for ChromaDB.
    Uses all-MiniLM-L6-v2 by default (free, runs locally).
    """

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or EMBEDDING_MODEL
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def __call__(self, input: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(input, convert_to_numpy=True)
        return embeddings.tolist()


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------
class VectorStore:
    """
    ChromaDB-backed vector store with persistent storage.
    - Initialize with persistent directory from config.
    - Generate embeddings via sentence-transformers.
    - Index chunks and query by text.
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ):
        self.persist_dir = persist_dir or CHROMA_PERSIST_DIR
        self.collection_name = collection_name or CHROMA_COLLECTION_NAME
        self.embedding_model_name = embedding_model or EMBEDDING_MODEL
        self._embedding_fn = LocalEmbeddingFunction(self.embedding_model_name)
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection = None

    @property
    def client(self) -> chromadb.PersistentClient:
        if self._client is None:
            Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=Settings(anonymized_telemetry=False),
            )
        return self._client

    @property
    def collection(self):
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Financial document chunks"},
            )
        return self._collection

    def _documents_to_ids_texts_metadatas(
        self,
        chunks: List[Document],
        id_prefix: str = "chunk",
    ) -> tuple:
        ids: List[str] = []
        texts: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        for i, doc in enumerate(chunks):
            ids.append(f"{id_prefix}_{i}")
            texts.append(doc.page_content)
            # ChromaDB accepts only str, int, float, bool in metadata
            meta = {}
            for k, v in doc.metadata.items():
                if v is None:
                    continue
                if isinstance(v, (str, int, float, bool)):
                    meta[k] = v
                else:
                    meta[k] = str(v)
            metadatas.append(meta)
        return ids, texts, metadatas

    def index_chunks(
        self,
        chunks: List[Document],
        collection_name: Optional[str] = None,
        clear_existing: bool = False,
    ) -> int:
        """
        Embed all chunks and add them to ChromaDB.
        If clear_existing is True, deletes the collection and recreates it.
        Returns the number of chunks indexed.
        """
        if not chunks:
            return 0
        name = collection_name or self.collection_name
        if clear_existing:
            try:
                self.client.delete_collection(name)
            except Exception:
                pass
            self._collection = self.client.create_collection(
                name=name,
                metadata={"description": "Financial document chunks"},
            )
        else:
            self._collection = self.client.get_or_create_collection(
                name=name,
                metadata={"description": "Financial document chunks"},
            )
        ids, texts, metadatas = self._documents_to_ids_texts_metadatas(chunks)
        embeddings = self._embedding_fn(texts)
        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        return len(chunks)

    def query(
        self,
        query_text: str,
        top_k: Optional[int] = None,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """
        Run similarity search. Returns LangChain Documents with metadata.
        """
        top_k = top_k or DEFAULT_TOP_K
        query_embedding = self._embedding_fn([query_text])[0]
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        docs: List[Document] = []
        if not results["documents"] or not results["documents"][0]:
            return docs
        for i, text in enumerate(results["documents"][0]):
            meta = (results["metadatas"][0] or [{}])[i] or {}
            if results.get("distances") and results["distances"][0]:
                meta["distance"] = float(results["distances"][0][i])
            docs.append(Document(page_content=text, metadata=meta))
        return docs

    def query_by_company(
        self,
        query_text: str,
        company_name: str,
        top_k: Optional[int] = None,
    ) -> List[Document]:
        """Filter results by company name (metadata)."""
        return self.query(
            query_text,
            top_k=top_k,
            where={"company": company_name},
        )

    def count(self) -> int:
        """Return number of items in the collection."""
        return self.collection.count()


# ---------------------------------------------------------------------------
# Convenience: one-shot index and test query
# ---------------------------------------------------------------------------
def index_raw_documents(clear_existing: bool = True) -> int:
    """
    Load PDFs from data/raw, chunk them, and index into ChromaDB.
    Returns number of chunks indexed.
    """
    from src.document_loader import load_and_chunk_documents

    chunks = load_and_chunk_documents()
    store = VectorStore()
    return store.index_chunks(chunks, clear_existing=clear_existing)


def run_test_query(query_text: str = "What was Apple's revenue in 2024?", top_k: int = 5) -> List[Document]:
    """
    Run a simple query against the vector store (for testing).
    """
    store = VectorStore()
    return store.query(query_text, top_k=top_k)
