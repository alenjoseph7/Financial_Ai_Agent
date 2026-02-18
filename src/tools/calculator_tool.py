"""
Financial calculations tool: ratios, growth rates, etc.
Safe eval for numeric expressions; no execution of arbitrary code.
"""

import re
from typing import Optional
from langchain.tools import Tool


def _safe_financial_calc(expression: str) -> str:
    """
    Evaluate simple financial math: numbers, +, -, *, /, (, ).
    Reject any non-numeric/symbol input for safety.
    """
    expr = expression.strip()
    if not expr:
        return "No expression provided."
    # Allow only digits, spaces, + - * / ( ) .
    if not re.match(r"^[\d\s+\-*/().]+$", expr):
        return "Invalid characters in expression. Use only numbers and + - * / ( )."
    try:
        result = eval(expr)
        return str(round(result, 4))
    except Exception as e:
        return f"Calculation error: {e}"


def _growth_rate(past: float, current: float) -> str:
    """Year-over-year growth rate: (current - past) / past * 100."""
    if past == 0:
        return "Cannot compute growth rate: past value is zero."
    return str(round((current - past) / past * 100, 2)) + "%"


def get_calculator_tool() -> Tool:
    """Return a Tool for safe financial calculations."""
    return Tool(
        name="financial_calculator",
        description=(
            "Compute financial numbers: ratios, growth, simple math. "
            "Input: a mathematical expression using numbers and + - * / ( ), e.g. '1000 * 1.05' or ' (5000 - 4000) / 4000 * 100' for growth."
        ),
        func=_safe_financial_calc,
    )
