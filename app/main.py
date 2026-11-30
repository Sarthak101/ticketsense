"""Production FastAPI application for TicketSense.

Provides low-latency (<45ms) support ticket categorization,
probabilistic confidence estimates, explainability feature attributions,
guardrails for human triage, batch scoring, and an interactive web demo.
"""

import time
from pathlib import Path
from typing import Dict, Any, List
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse

from app.schemas import (
    TicketRequest,
    TicketPredictionResponse,
    BatchTicketRequest,
    BatchTicketResponse,
    ModelInfoResponse,
    ClassConfidence,
    FeatureContribution
)
from ticketsense.predict import get_classifier_service

app = FastAPI(
    title="TicketSense API",
    description="Production-grade Supervised NLP Support Ticket Classification & MLOps Service",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Enable CORS for web portals and dashboards
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", tags=["General"])
def root():
    """Root metadata and system status."""
    return {
        "service": "TicketSense API",
        "version": "1.0.0",
        "status": "operational",
        "interactive_demo": "/demo",
        "dashboard_url": "/dashboard",
        "docs_url": "/docs",
        "predict_endpoint": "/api/v1/predict"
    }

@app.get("/health", tags=["Health"])
def health_check():
    """Service health and model readiness probe."""
    service = get_classifier_service()
    return {
        "status": "healthy" if service.is_loaded else "degraded",
        "model_loaded": service.is_loaded,
        "classes_count": len(service.classes),
        "timestamp": time.time()
    }

@app.get("/api/v1/model-info", response_model=ModelInfoResponse, tags=["Model Info"])
def get_model_info():
    """Retrieve model architecture, classes, and cross-validation benchmark metrics."""
    service = get_classifier_service()
    if not service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not yet loaded."
        )
    return {
        "model_name": "TicketSense LinearSVC Classifier",
        "version": "1.0.0",
        "classes": service.classes,
        "metrics": service.metrics,
        "status": "trained_and_calibrated"
    }

@app.post("/api/v1/predict", response_model=TicketPredictionResponse, tags=["Inference"])
def predict_ticket(request: TicketRequest):
    """Classify a single support ticket.
    
    Returns the predicted operational queue, confidence score, class probability distribution,
    explainability word attributions, and a triage flag for ambiguous/OOD queries.
    """
    service = get_classifier_service()
    try:
        result = service.predict_one(text=request.text, subject=request.subject)
        return {
            "ticket_id": request.ticket_id,
            "predicted_category": result["predicted_category"],
            "confidence_score": result["confidence_score"],
            "probabilities": [ClassConfidence(**p) for p in result["probabilities"]],
            "latency_ms": result["latency_ms"],
            "needs_human_triage": result["needs_human_triage"],
            "triage_reason": result["triage_reason"],
            "top_features": [FeatureContribution(**f) for f in result["top_features"]],
            "model_version": "1.0.0"
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(e)}"
        )

@app.post("/api/v1/predict/batch", response_model=BatchTicketResponse, tags=["Inference"])
def predict_batch_tickets(request: BatchTicketRequest):
    """Batch classify up to 200 support tickets in a single high-throughput call."""
    service = get_classifier_service()
    items = [(t.ticket_id, t.text, t.subject) for t in request.tickets]
    try:
        batch_res = service.predict_batch(items)
        preds = []
        for p in batch_res["predictions"]:
            preds.append(TicketPredictionResponse(
                ticket_id=p["ticket_id"],
                predicted_category=p["predicted_category"],
                confidence_score=p["confidence_score"],
                probabilities=[ClassConfidence(**c) for c in p["probabilities"]],
                latency_ms=p["latency_ms"],
                needs_human_triage=p.get("needs_human_triage", False),
                triage_reason=p.get("triage_reason"),
                top_features=[FeatureContribution(**f) for f in p.get("top_features", [])],
                model_version=p["model_version"]
            ))
        return {
            "predictions": preds,
            "total_processed": batch_res["total_processed"],
            "total_latency_ms": batch_res["total_latency_ms"],
            "avg_latency_ms": batch_res["avg_latency_ms"]
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch inference error: {str(e)}"
        )

@app.get("/api/v1/benchmark", tags=["Benchmarking"])
def run_latency_benchmark():
    """Run an automated latency benchmark of 50 sample classifications and report SLA statistics."""
    service = get_classifier_service()
    test_queries = [
        "Refund request for accidental subscription upgrade on corporate card",
        "The REST API endpoint is failing with HTTP 500 error",
        "Application is throwing a null pointer exception on the server",
        "Please cancel my subscription before next billing cycle",
        "I am extremely frustrated with this repeated delay in resolution",
        "We want to upgrade our plan from Pro to Enterprise tier"
    ]
    
    latencies = []
    for _ in range(50):
        t = test_queries[_ % len(test_queries)]
        res = service.predict_one(t)
        latencies.append(res["latency_ms"])
        
    latencies.sort()
    p50 = latencies[int(len(latencies) * 0.50)]
    p95 = latencies[int(len(latencies) * 0.95)]
    p99 = latencies[int(len(latencies) * 0.99)]
    avg_latency = sum(latencies) / len(latencies)
    
    return {
        "iterations": len(latencies),
        "target_sla_ms": 45.0,
        "sla_met": p99 < 45.0,
        "avg_latency_ms": round(avg_latency, 2),
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
        "p99_latency_ms": round(p99, 2),
        "samples_per_second": round(1000.0 / avg_latency if avg_latency > 0 else 10000.0, 1)
    }

@app.get("/artifacts/confusion_matrix.png", tags=["Artifacts"])
def get_confusion_matrix_image():
    """Serve generated confusion matrix heatmap image."""
    base_dir = Path(__file__).resolve().parent.parent
    img_path = base_dir / "artifacts" / "confusion_matrix.png"
    if img_path.exists():
        return FileResponse(str(img_path), media_type="image/png")
    raise HTTPException(status_code=404, detail="Confusion matrix image not found.")

@app.get("/demo", response_class=HTMLResponse, tags=["Demo UI"])
@app.get("/dashboard", response_class=HTMLResponse, tags=["Demo UI"])
def interactive_demo():
    """Interactive MLOps & NLP classification studio UI."""
    base_dir = Path(__file__).resolve().parent.parent
    ui_path = base_dir / "ui" / "index.html"
    if ui_path.exists():
        with open(ui_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>TicketSense Studio: UI file not found.</h1>", status_code=404)
