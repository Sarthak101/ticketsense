"""Direct endpoint tests for TicketSense FastAPI application."""

import pytest
from app.main import (
    root,
    health_check,
    get_model_info,
    predict_ticket,
    predict_batch_tickets,
    run_latency_benchmark
)
from app.schemas import TicketRequest, BatchTicketRequest

def test_root_endpoint():
    res = root()
    assert res["status"] == "operational"
    assert res["service"] == "TicketSense API"

def test_health_check():
    res = health_check()
    assert res["status"] == "healthy"
    assert res["model_loaded"] is True
    assert res["classes_count"] == 6

def test_model_info():
    res = get_model_info()
    assert len(res["classes"]) == 6
    assert "metrics" in res
    assert res["status"] == "trained_and_calibrated"
    assert res["metrics"]["dataset_name"] == "cngchis/Support-Ticket-Router-12K-Cleaned"

def test_predict_ticket_latency_sla():
    req = TicketRequest(
        text="The REST API endpoint POST /v1/webhooks is returning a 504 gateway timeout error.",
        subject="Critical API Outage",
        ticket_id="TEST-101"
    )
    res = predict_ticket(req)
    assert res["ticket_id"] == "TEST-101"
    assert res["predicted_category"] == "api"
    assert res["confidence_score"] > 0.50
    assert len(res["probabilities"]) == 6
    assert "needs_human_triage" in res
    assert "top_features" in res
    assert len(res["top_features"]) > 0
    # Sub-45ms SLA assertion
    assert res["latency_ms"] < 45.0

def test_predict_batch_tickets():
    req = BatchTicketRequest(
        tickets=[
            TicketRequest(text="Please cancel my subscription renewal before next month", ticket_id="T-1"),
            TicketRequest(text="We want to upgrade our plan from Professional to Enterprise tier", ticket_id="T-2"),
            TicketRequest(text="Disputing a duplicate charge on our credit card invoice", ticket_id="T-3")
        ]
    )
    res = predict_batch_tickets(req)
    assert res["total_processed"] == 3
    assert len(res["predictions"]) == 3
    assert res["avg_latency_ms"] < 45.0
    categories = [p.predicted_category if hasattr(p, "predicted_category") else p["predicted_category"] for p in res["predictions"]]
    assert "cancellation" in categories
    assert "upgrade" in categories
    assert "billing" in categories

def test_benchmark_endpoint():
    res = run_latency_benchmark()
    assert res["sla_met"] is True
    assert res["p99_latency_ms"] < 45.0
    assert res["iterations"] == 50

def test_interactive_demo_ui():
    from app.main import interactive_demo
    res = interactive_demo()
    assert res.status_code == 200
    assert "TicketSense" in res.body.decode("utf-8")
    assert "Live Ticket Triage" in res.body.decode("utf-8")

def test_confusion_matrix_image():
    from app.main import get_confusion_matrix_image
    res = get_confusion_matrix_image()
    assert res.status_code == 200
    assert res.media_type == "image/png"

