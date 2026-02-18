"""
RAG search tool over the financial document vector store.
Exposes a LangChain-style tool that queries ChromaDB and returns relevant chunks.
"""

from typing import Optional, List
from langchain.tools import Tool
from langchain.schema import Document

from src.vector_store import VectorStore
from src.config import DEFAULT_TOP_K


def _run_retrieval(
    query: str,
    top_k: Optional[int] = None,
    company_filter: Optional[str] = None,
) -> str:
    """
    Run similarity search and return concatenated chunk text for the agent.
    """
    store = VectorStore()
    if company_filter and company_filter.strip():
        docs = store.query_by_company(query, company_filter.strip(), top_k=top_k or DEFAULT_TOP_K)
    else:
        docs = store.query(query, top_k=top_k or DEFAULT_TOP_K)
    if not docs:
        return "No relevant documents found."
    parts: List[str] = []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata
        source = meta.get("source", "unknown")
        page = meta.get("page", "")
        company = meta.get("company", "")
        parts.append(f"[{i}] (source: {source}, page: {page}, company: {company})\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def get_retrieval_tool(top_k: Optional[int] = None) -> Tool:
    """
    Return a LangChain Tool that searches the vector store.
    Input: natural language query (and optionally company name in format 'query | company').
    """
    def _invoke(q: str) -> str:
        company_filter = None
        if "|" in q:
            q, company_filter = q.split("|", 1)
        return _run_retrieval(q.strip(), top_k=top_k, company_filter=company_filter)

    return Tool(
        name="financial_document_search",
        description=(
            "Search the vector database of financial documents (10-K, 10-Q filings). "
            "Input: a natural language question, e.g. 'What was Apple revenue in 2024?'. "
            "Optional: append ' | CompanyName' to filter by company (e.g. 'revenue | Apple')."
        ),
        func=_invoke,
    )
