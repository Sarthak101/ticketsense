"""Unit tests for text preprocessing."""

import pytest
from ticketsense.preprocessing import clean_text, batch_clean

def test_clean_text_basic():
    raw = "Our production server is throwing 500 errors! Please help us ASAP."
    cleaned = clean_text(raw)
    assert "production" in cleaned
    assert "server" in cleaned
    assert "help" in cleaned

def test_clean_text_removes_urls_and_emails():
    raw = "Check our logs at https://dashboard.example.com/logs or email admin@company.com"
    cleaned = clean_text(raw)
    assert "url_token" in cleaned
    assert "email_token" in cleaned
    assert "https" not in cleaned
    assert "@" not in cleaned

def test_clean_text_empty_and_none():
    assert clean_text("") == ""
    assert clean_text(None) == ""
    assert clean_text("   ") == ""

def test_batch_clean():
    texts = ["Invoice payment failed", "Database CPU at 100%"]
    cleaned = batch_clean(texts)
    assert len(cleaned) == 2
    assert "invoce" in cleaned[0] or "invoice" in cleaned[0]
