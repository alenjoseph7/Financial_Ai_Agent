"""
Guardrails: PII filter and input validation for user queries and tool inputs.
"""

import re
from typing import Tuple


# Simple patterns that might indicate PII (for redaction in logs or outputs)
SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PHONE_PATTERN = re.compile(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b")
EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")


def redact_pii(text: str) -> str:
    """Replace SSN, phone, email with placeholders."""
    text = SSN_PATTERN.sub("[SSN_REDACTED]", text)
    text = PHONE_PATTERN.sub("[PHONE_REDACTED]", text)
    text = EMAIL_PATTERN.sub("[EMAIL_REDACTED]", text)
    return text


def contains_pii(text: str) -> bool:
    """Return True if text appears to contain PII."""
    return bool(SSN_PATTERN.search(text) or PHONE_PATTERN.search(text) or EMAIL_PATTERN.search(text))


def validate_query(query: str, max_length: int = 2000) -> Tuple[bool, str]:
    """
    Validate user query: length and basic safety.
    Returns (is_valid, error_message).
    """
    if not query or not query.strip():
        return False, "Query cannot be empty."
    if len(query) > max_length:
        return False, f"Query too long (max {max_length} characters)."
    return True, ""


def apply_guardrails(text: str, redact: bool = True) -> str:
    """
    Apply guardrails to text: optionally redact PII.
    """
    return redact_pii(text) if redact else text
