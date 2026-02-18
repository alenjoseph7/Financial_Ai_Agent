"""
Tests for the agent and tool orchestration.
"""

import pytest
from src.agent import get_agent_tools, run_agent_query


def test_get_agent_tools():
    tools = get_agent_tools()
    names = [t.name for t in tools]
    assert "financial_document_search" in names
    assert "summarize_documents" in names
    assert "financial_calculator" in names


def test_run_agent_query_fallback():
    # Without vector store populated, may return "No relevant documents" or similar
    out = run_agent_query("What was revenue?")
    assert isinstance(out, str)
    assert len(out) >= 1
