"""
Financial AI Agent - uses retrieval + LLM to answer questions.
"""

from typing import List, Optional

from src.prompts import FINANCIAL_AGENT_SYSTEM
from src.tools.retrieval_tool import get_retrieval_tool
from src.tools.summarizer_tool import get_summarizer_tool
from src.tools.calculator_tool import get_calculator_tool


def get_agent_tools() -> List:
    return [
        get_retrieval_tool(),
        get_summarizer_tool(),
        get_calculator_tool(),
    ]


def run_agent_query(query: str, tools: Optional[List] = None) -> str:
    from src.config import GROQ_API_KEY

    tools = tools or get_agent_tools()
    retrieval_tool = next((t for t in tools if t.name == "financial_document_search"), None)
    if not retrieval_tool:
        return "Retrieval tool not available."

    # Step 1: Always retrieve relevant documents first
    retrieved_context = retrieval_tool.invoke(query)

    # If no LLM key, just return raw retrieval
    if not GROQ_API_KEY:
        return retrieved_context

    try:
        from langchain_groq import ChatGroq
        from langchain_core.messages import SystemMessage, HumanMessage

        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=GROQ_API_KEY,
            temperature=0,
        )

        # Step 2: Send retrieved context + question to LLM
        messages = [
            SystemMessage(content=FINANCIAL_AGENT_SYSTEM),
            HumanMessage(content=f"""Based on the following financial document excerpts, answer the user's question.
Always cite the source document and page number in your answer.
If the information is not available in the excerpts, say so clearly.

DOCUMENT EXCERPTS:
{retrieved_context}

USER QUESTION: {query}

Provide a clear, concise answer with specific numbers and citations:"""),
        ]

        response = llm.invoke(messages)
        return response.content

    except Exception as e:
        return f"Agent error: {e}. Fallback retrieval:\n\n{retrieved_context}"