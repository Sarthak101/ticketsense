"""Unit tests for model loading and pipeline inference on 12K Support-Ticket-Router."""

import pytest
from ticketsense.predict import get_classifier_service

def test_service_initialization():
    service = get_classifier_service()
    assert service.is_loaded is True
    assert len(service.classes) == 6
    expected_classes = ["api", "billing", "cancellation", "complaint", "technical", "upgrade"]
    assert sorted(service.classes) == sorted(expected_classes)

def test_predict_one_structure():
    service = get_classifier_service()
    res = service.predict_one("I need to dispute an incorrect billing charge on my monthly invoice.")
    assert "predicted_category" in res
    assert "confidence_score" in res
    assert "probabilities" in res
    assert "latency_ms" in res
    assert res["predicted_category"] == "billing"
    assert res["confidence_score"] > 0.50
    assert res["latency_ms"] < 45.0  # Sub-45ms SLA assertion

def test_predict_all_six_classes():
    service = get_classifier_service()
    test_cases = [
        ("The API endpoint /v1/orders is failing with HTTP 500 timeout error", "api"),
        ("I have an incorrect charge on my credit card statement invoice", "billing"),
        ("Please cancel my subscription and delete my account immediately", "cancellation"),
        ("I am extremely frustrated with your terrible customer service delay", "complaint"),
        ("Application crashes with a memory leak error on our production server", "technical"),
        ("We would like to upgrade our workspace to the enterprise plan", "upgrade"),
    ]
    for text, expected in test_cases:
        res = service.predict_one(text)
        assert res["predicted_category"] == expected

def test_explainability_and_triage_guardrails():
    service = get_classifier_service()
    
    # 1. Normal high-confidence domain ticket
    res_normal = service.predict_one("I need to dispute an incorrect billing charge on my monthly invoice.")
    assert res_normal["needs_human_triage"] is False
    assert res_normal["triage_reason"] is None
    assert len(res_normal["top_features"]) > 0
    words = [f["word"] for f in res_normal["top_features"]]
    assert any("bill" in w or "charg" in w or "invoic" in w for w in words)
    assert all("importance" in f for f in res_normal["top_features"])

    # 2. Complete Out-of-Distribution / Zero-vocabulary gibberish
    res_ood = service.predict_one("xylophone quokka zamboni baboon")
    assert res_ood["needs_human_triage"] is True
    assert "Out-of-distribution" in res_ood["triage_reason"]
    assert res_ood["top_features"] == []

    # 3. Low confidence / ambiguous multi-intent query
    res_ambiguous = service.predict_one("Hello I have a quick comment about something maybe")
    assert "needs_human_triage" in res_ambiguous

