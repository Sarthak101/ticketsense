"""Pydantic v2 schemas for TicketSense REST API."""

from typing import List, Optional
from pydantic import BaseModel, Field, ConfigDict

class TicketRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "The REST API endpoint is returning 500 internal server error.",
                "subject": "API Timeout",
                "ticket_id": "TIC-99120"
            }
        }
    )
    text: str = Field(..., min_length=3, description="Support ticket subject and/or body text.")
    subject: Optional[str] = Field(None, description="Optional ticket subject line.")
    ticket_id: Optional[str] = Field(None, description="Optional client-side tracking ID.")

class ClassConfidence(BaseModel):
    category: str
    probability: float

class FeatureContribution(BaseModel):
    word: str
    importance: float

class TicketPredictionResponse(BaseModel):
    ticket_id: Optional[str]
    predicted_category: str
    confidence_score: float
    probabilities: List[ClassConfidence]
    latency_ms: float
    needs_human_triage: bool = False
    triage_reason: Optional[str] = None
    top_features: List[FeatureContribution] = []
    model_version: str = "1.0.0"

class BatchTicketRequest(BaseModel):
    tickets: List[TicketRequest] = Field(..., min_length=1, max_length=200)

class BatchTicketResponse(BaseModel):
    predictions: List[TicketPredictionResponse]
    total_processed: int
    total_latency_ms: float
    avg_latency_ms: float

class ModelInfoResponse(BaseModel):
    model_name: str
    version: str
    classes: List[str]
    metrics: dict
    status: str
