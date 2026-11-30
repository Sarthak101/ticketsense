"""Model pipeline architecture and construction for TicketSense.

Supports:
1. Baseline: Logistic Regression with TF-IDF n-grams
2. Benchmark: Calibrated Linear Support Vector Classifier (LinearSVC)
"""

from typing import Tuple, Dict, Any
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV


def build_tfidf_vectorizer(
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_df: float = 0.95,
    max_features: int = 25000,
    sublinear_tf: bool = True
) -> TfidfVectorizer:
    """Build tuned TF-IDF vectorizer for support ticket vocabulary."""
    return TfidfVectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
        strip_accents="unicode"
    )


def build_logistic_regression_pipeline(
    C: float = 2.0,
    max_iter: int = 1000,
    class_weight: str = "balanced"
) -> Pipeline:
    """Build end-to-end TF-IDF + Logistic Regression baseline pipeline."""
    return Pipeline([
        ("tfidf", build_tfidf_vectorizer()),
        ("classifier", LogisticRegression(
            C=C,
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=42,
            solver="lbfgs"
        ))
    ])


def build_linear_svm_pipeline(
    C: float = 1.0,
    class_weight: str = "balanced",
    calibrate: bool = True
) -> Pipeline:
    """Build end-to-end TF-IDF + Linear SVM pipeline with calibrated probability output."""
    base_svc = LinearSVC(
        C=C,
        class_weight=class_weight,
        random_state=42,
        dual=False,
        max_iter=2000
    )
    
    # CalibratedClassifierCV wraps LinearSVC with Platt scaling / isotonic regression
    # to output well-calibrated class probabilities and confidence scores
    classifier = CalibratedClassifierCV(estimator=base_svc, cv=3) if calibrate else base_svc
    
    return Pipeline([
        ("tfidf", build_tfidf_vectorizer()),
        ("classifier", classifier)
    ])
