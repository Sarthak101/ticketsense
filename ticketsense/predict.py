"""Inference engine with explainability and confidence guardrails for TicketSense.

Loads serialized pipeline, runs preprocessing, predicts class probabilities,
extracts top feature attributions, and checks for out-of-distribution / uncertainty.
"""

import time
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import joblib
import numpy as np

from ticketsense.preprocessing import clean_text

class TicketClassifierService:
    """Production inference service wrapping the trained TF-IDF + Classifier pipeline."""

    CONFIDENCE_THRESHOLD = 0.65

    def __init__(self, model_path: Optional[str] = None, metrics_path: Optional[str] = None):
        base_dir = Path(__file__).resolve().parent.parent
        self.model_path = Path(model_path) if model_path else base_dir / "artifacts" / "model.joblib"
        self.metrics_path = Path(metrics_path) if metrics_path else base_dir / "artifacts" / "metrics.json"
        
        self.pipeline = None
        self.classes: List[str] = []
        self.metrics: Dict[str, Any] = {}
        self.is_loaded = False
        self._feature_names = None
        self._base_estimator = None
        
        self._load()

    def _load(self):
        """Load model pipeline and metrics metadata."""
        if self.model_path.exists():
            self.pipeline = joblib.load(self.model_path)
            if hasattr(self.pipeline, "classes_"):
                self.classes = list(self.pipeline.classes_)
            elif hasattr(self.pipeline.named_steps["classifier"], "classes_"):
                self.classes = list(self.pipeline.named_steps["classifier"].classes_)
                
            # Extract vectorizer vocabulary and base classifier weights for fast explainability
            try:
                vec = self.pipeline.named_steps["tfidf"]
                self._feature_names = vec.get_feature_names_out()
                clf = self.pipeline.named_steps["classifier"]
                if hasattr(clf, "calibrated_classifiers_"):
                    self._base_estimator = clf.calibrated_classifiers_[0].estimator
                else:
                    self._base_estimator = clf
            except Exception:
                self._feature_names = None
                self._base_estimator = None
                
            self.is_loaded = True
        else:
            self.is_loaded = False

        if self.metrics_path.exists():
            with open(self.metrics_path, "r", encoding="utf-8") as f:
                self.metrics = json.load(f)

    def explain_prediction(self, text: str, target_class: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Compute exact linear feature attribution weights (Explainability / SHAP approximation)."""
        if self._feature_names is None or self._base_estimator is None:
            return []

        try:
            vec = self.pipeline.named_steps["tfidf"]
            X_vec = vec.transform([text])
            if X_vec.nnz == 0:
                return []

            class_idx = self.classes.index(target_class)
            coefs = self._base_estimator.coef_[class_idx]
            
            # Non-zero indices for this text
            indices = X_vec.indices
            data = X_vec.data
            
            attributions = []
            for idx, val in zip(indices, data):
                weight = float(coefs[idx])
                contribution = float(val * weight)
                attributions.append({
                    "word": str(self._feature_names[idx]),
                    "importance": round(contribution, 4)
                })
                
            # Sort by positive contribution
            attributions.sort(key=lambda x: x["importance"], reverse=True)
            return attributions[:top_k]
        except Exception:
            return []

    def predict_one(self, text: str, subject: Optional[str] = None) -> Dict[str, Any]:
        """Classify a single support ticket and return probabilities, explainability, and triage flags."""
        if not self.is_loaded:
            self._load()
            if not self.is_loaded:
                raise RuntimeError("Model artifact not found. Please run ticketsense.train first.")

        t0 = time.perf_counter()
        
        combined_text = f"{subject} - {text}" if subject else text
        cleaned = clean_text(combined_text)
        
        # Check vocabulary presence (OOD detection)
        vec = self.pipeline.named_steps["tfidf"]
        X_vec = vec.transform([cleaned])
        has_domain_vocab = X_vec.nnz > 0
        
        # Predict class and probabilities
        pred_label = self.pipeline.predict([cleaned])[0]
        
        if hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba([cleaned])[0]
        else:
            probs = np.zeros(len(self.classes))
            pred_idx = self.classes.index(pred_label)
            probs[pred_idx] = 1.0

        latency_ms = (time.perf_counter() - t0) * 1000

        prob_list = [
            {"category": cat, "probability": round(float(prob), 4)}
            for cat, prob in zip(self.classes, probs)
        ]
        prob_list.sort(key=lambda x: x["probability"], reverse=True)
        confidence = float(probs[self.classes.index(pred_label)])

        # Guardrail: Check if ticket needs human review / triage
        needs_human_triage = False
        triage_reason = None

        if not has_domain_vocab:
            needs_human_triage = True
            triage_reason = "Out-of-distribution query: zero recognized enterprise domain vocabulary."
        elif confidence < self.CONFIDENCE_THRESHOLD:
            needs_human_triage = True
            triage_reason = f"Low confidence ({confidence*100:.1f}% < {self.CONFIDENCE_THRESHOLD*100:.0f}%): ambiguous intent."

        # Compute explainability feature attributions
        top_features = self.explain_prediction(cleaned, str(pred_label), top_k=5)

        return {
            "predicted_category": str(pred_label),
            "confidence_score": round(confidence, 4),
            "probabilities": prob_list,
            "latency_ms": round(latency_ms, 2),
            "needs_human_triage": needs_human_triage,
            "triage_reason": triage_reason,
            "top_features": top_features
        }

    def predict_batch(self, items: List[Tuple[Optional[str], str, Optional[str]]]) -> Dict[str, Any]:
        """Classify a batch of tickets efficiently."""
        if not self.is_loaded:
            self._load()
            if not self.is_loaded:
                raise RuntimeError("Model artifact not found.")

        t0 = time.perf_counter()
        results = []
        for tid, text, subject in items:
            res = self.predict_one(text, subject)
            res["ticket_id"] = tid
            res["model_version"] = "1.0.0"
            results.append(res)
            
        total_latency_ms = (time.perf_counter() - t0) * 1000

        return {
            "predictions": results,
            "total_processed": len(items),
            "total_latency_ms": round(total_latency_ms, 2),
            "avg_latency_ms": round(total_latency_ms / len(items), 2)
        }

# Global singleton service
_service_instance: Optional[TicketClassifierService] = None

def get_classifier_service() -> TicketClassifierService:
    global _service_instance
    if _service_instance is None:
        _service_instance = TicketClassifierService()
    return _service_instance
