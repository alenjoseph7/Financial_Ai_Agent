"""
Summarizer tool for retrieved financial text.
Can be wired to an LLM (e.g. Groq) to summarize chunks. Placeholder implementation.
"""

from typing import Optional
from langchain.tools import Tool


def _summarize_text(text: str, max_sentences: Optional[int] = 5) -> str:
    """
    Placeholder: return first max_sentences sentences.
    Replace with LLM-based summarization when Groq is configured.
    """
    sentences = [s.strip() for s in text.replace("\n", " ").split(". ") if s.strip()]
    if not sentences:
        return text[:500] if len(text) > 500 else text
    limit = max_sentences or 5
    selected = sentences[:limit]
    last = selected[-1].rstrip() if selected else ""
    return ". ".join(selected) + ("." if last and last[-1] != "." else "")


def get_summarizer_tool(max_sentences: int = 5) -> Tool:
    """Return a Tool that summarizes long retrieved text."""
    return Tool(
        name="summarize_documents",
        description="Summarize the given financial document text into a few key sentences.",
        func=lambda x: _summarize_text(x, max_sentences=max_sentences),
    )
