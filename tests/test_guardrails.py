"""
Tests for guardrails: PII redaction and input validation.
"""

import pytest
from src.tools.guardrails import redact_pii, contains_pii, validate_query, apply_guardrails


def test_redact_ssn():
    assert "[SSN_REDACTED]" in redact_pii("SSN: 123-45-6789")
    assert "123-45-6789" not in redact_pii("123-45-6789")


def test_redact_phone():
    assert "[PHONE_REDACTED]" in redact_pii("Call 555-123-4567")
    assert "555-123-4567" not in redact_pii("555-123-4567")


def test_redact_email():
    assert "[EMAIL_REDACTED]" in redact_pii("Contact: user@example.com")
    assert "user@example.com" not in redact_pii("user@example.com")


def test_contains_pii():
    assert contains_pii("123-45-6789") is True
    assert contains_pii("hello world") is False


def test_validate_query_empty():
    valid, msg = validate_query("")
    assert valid is False
    assert "empty" in msg.lower()


def test_validate_query_ok():
    valid, msg = validate_query("What was revenue?")
    assert valid is True


def test_apply_guardrails():
    out = apply_guardrails("SSN 123-45-6789 here")
    assert "123-45-6789" not in out
