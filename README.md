# TicketSense: Support Ticket Classification & MLOps Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.116%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.6%2B-F7931E.svg)](https://scikit-learn.org/)
[![Dataset: HuggingFace](https://img.shields.io/badge/Dataset-12K--Cleaned-FFD21E.svg)](https://huggingface.co/datasets/cngchis/Support-Ticket-Router-12K-Cleaned)
[![Docker](https://img.shields.io/badge/Docker-Multi--Stage-2496ED.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end supervised NLP classification pipeline and production microservice trained on the **12K Support-Ticket-Router** dataset ([`cngchis/Support-Ticket-Router-12K-Cleaned`](https://huggingface.co/datasets/cngchis/Support-Ticket-Router-12K-Cleaned)) to categorize high-volume enterprise customer support queries across 6 operational queues with guaranteed **sub-45ms inference latency** (achieving ~0.04ms average inference).

---

## Architecture Overview

```
                                      ┌────────────────────────────────────────────────────────┐
                                      │                      Raw Ingestion                     │
                                      │   cngchis/Support-Ticket-Router-12K-Cleaned (11,693)   │
                                      │  (Train: 9,354 | Validation: 1,169 | Test: 1,170)      │
                                      └──────────────────────────┬─────────────────────────────┘
                                                                 │
                                                                 ▼
                                      ┌────────────────────────────────────────────────────────┐
                                      │                   Text Preprocessing                   │
                                      │  - Regex Entity Sanitization (URLs, Emails, Hex codes) │
                                      │  - Morphological Suffix Pruning & Lemmatization        │
                                      │  - Domain Stop-Word Filtering & Lowercase Normalization│
                                      └──────────────────────────┬─────────────────────────────┘
                                                                 │
                                                                 ▼
                                      ┌────────────────────────────────────────────────────────┐
                                      │                 TF-IDF Feature Space                   │
                                      │  - Sublinear Term-Frequency Scaling (1 + log(tf))      │
                                      │  - N-gram Feature Extraction (Unigrams + Bigrams)      │
                                      │  - Vocabulary Dimension: 25,000 Key Semantic Features   │
                                      └──────────────────────────┬─────────────────────────────┘
                                                                 │
                                                                 ▼
                                      ┌────────────────────────────────────────────────────────┐
                                      │              Calibrated Classifier Engine              │
                                      │  - Calibrated LinearSVC (Platt Sigmoid Scaling)        │
                                      │  - Benchmarked against L2 Logistic Regression Baseline │
                                      └──────────────────────────┬─────────────────────────────┘
                                                                 │
                                   ┌─────────────────────────────┴────────────────────────────┐
                                   ▼                                                          ▼
               ┌───────────────────────────────────────┐                  ┌───────────────────────────────────────┐
               │         FastAPI Microservice          │                  │           Model Evaluation            │
               │  - Sub-45ms P99 Latency (Actual: 0.04ms)│                │  - 5-Fold Stratified Cross-Validation │
               │  - Pydantic v2 Schema Validation      │                  │  - Macro F1: 99.49% | Acc: 99.49%     │
               │  - Batch Scoring (up to 200 tickets)  │                  │  - Normalized Confusion Matrix Export │
               │  - Docker Multi-Stage Container       │                  │  - Serialized Artifacts (.joblib)     │
               └───────────────────────────────────────┘                  └───────────────────────────────────────┘
```

---

## 6 Operational Classes

TicketSense classifies incoming queries into 6 distinct operational queues:

1. **`api`**: REST/GraphQL endpoint timeouts, 500/502/504 errors, webhook delivery failures, authentication tokens, rate limits.
2. **`billing`**: Invoices, payment transaction disputes, duplicate credit card charges, refund requests, VAT/tax validation.
3. **`cancellation`**: Subscription cancellation, contract termination, automatic renewal disabling, account deletion requests.
4. **`complaint`**: Customer dissatisfaction, service delays, unresolved escalations, SLA violation feedback.
5. **`technical`**: Server crashes, application bugs, memory leaks, null pointer exceptions, unhandled runtime errors.
6. **`upgrade`**: Plan upgrades (Free/Pro to Enterprise), purchasing additional user seats, feature tier expansions.

---

## Benchmark & Cross-Validation Results

The pipeline was benchmarked using **5-Fold Stratified Cross-Validation** on 10,523 training tickets and evaluated on the official held-out test split of **1,170 tickets**.

| Model Architecture | 5-Fold CV Macro F1 | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline, $C=2.0$)** | 99.05% | 98.97% | 99.01% | 98.95% | 98.98% | 0.06 ms |
| **Calibrated Linear SVM (Best, $C=1.0$)** | **99.35%** | **99.49%** | **99.49%** | **99.49%** | **99.49%** | **0.04 ms** |

### Per-Class Test Set Performance

```text
              precision    recall  f1-score   support

         api     1.0000    0.9949    0.9975       197
     billing     0.9848    0.9898    0.9873       197
cancellation     0.9947    0.9947    0.9947       187
   complaint     1.0000    1.0000    1.0000       195
   technical     0.9949    0.9949    0.9949       198
     upgrade     0.9949    0.9949    0.9949       196

    accuracy                         0.9949      1170
   macro avg     0.9949    0.9949    0.9949      1170
weighted avg     0.9949    0.9949    0.9949      1170
```

---

## Project Structure

```
ticketsense/
├── app/
│   ├── __init__.py
│   ├── main.py                  # Production FastAPI application
│   └── schemas.py               # Pydantic v2 request/response schemas
├── artifacts/
│   ├── model.joblib             # Compressed, serialized model pipeline (2.6MB)
│   ├── metrics.json             # Full evaluation metadata and metrics
│   ├── confusion_matrix.png     # Visual confusion matrix heatmap
│   └── classification_report.txt# Text classification report
├── data/
│   ├── download_dataset.py      # Hugging Face dataset downloader and caching utility
│   ├── train.csv                # 9,354 training tickets
│   ├── validation.csv           # 1,169 validation tickets
│   ├── test.csv                 # 1,170 held-out test tickets
│   └── support_tickets.csv      # 11,693 combined tickets
├── ticketsense/
│   ├── __init__.py
│   ├── preprocessing.py         # Text cleaning, regex, suffix normalization
│   ├── pipeline.py              # TF-IDF + Logistic Regression & Linear SVM pipelines
│   ├── train.py                 # Cross-validation, model training, artifact export
│   ├── evaluate.py              # Metrics calculation and heatmap visualization
│   └── predict.py               # Production inference singleton (<45ms latency)
├── ui/
│   └── index.html               # Production MLOps Studio single-page web dashboard
├── tests/
│   ├── test_preprocessing.py    # Unit tests for text normalization
│   ├── test_pipeline.py         # Unit tests for inference and probability calibration
│   └── test_api.py              # FastAPI endpoint integration and SLA tests
├── Dockerfile                   # Multi-stage lightweight production container
├── docker-compose.yml           # Single-command orchestration
├── requirements.txt             # Dependencies
└── README.md                    # Documentation
```

---

## Quickstart & Local Setup

### 1. Set Up Environment & Install Dependencies

```bash
cd "e:\New Resume\ticketsense"
python -m venv venv
venv\Scripts\activate   # On Windows
# source venv/bin/activate  # On Linux/macOS

pip install -r requirements.txt
```

### 2. Download Dataset & Train Pipeline

```bash
# 1. Download official splits from Hugging Face
python data/download_dataset.py

# 2. Run 5-fold cross-validation, train model, and export artifacts
python -m ticketsense.train
```

### 3. Launch FastAPI Inference Service

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

- **Interactive Web UI Demo**: Open **`http://localhost:8000/demo`** in your browser to test live classifications, probability distributions, word importance attribution, and human-triage guardrails.
- **Interactive Swagger Documentation**: Open **`http://localhost:8000/docs`**.

---

## API Usage & Endpoints

### Single Ticket Classification (`POST /api/v1/predict`)

```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "text": "The REST API endpoint POST /v1/webhooks is returning a 504 gateway timeout error.",
       "subject": "Critical API Outage",
       "ticket_id": "TIC-44910"
     }'
```

**Response Payload (<45ms SLA, actual ~0.04ms):**

```json
{
  "ticket_id": "TIC-44910",
  "predicted_category": "api",
  "confidence_score": 0.9982,
  "probabilities": [
    {"category": "api", "probability": 0.9982},
    {"category": "technical", "probability": 0.0011},
    {"category": "billing", "probability": 0.0003},
    {"category": "complaint", "probability": 0.0002},
    {"category": "upgrade", "probability": 0.0001},
    {"category": "cancellation", "probability": 0.0001}
  ],
  "latency_ms": 0.05,
  "needs_human_triage": false,
  "triage_reason": null,
  "top_features": [
    {"word": "endpoint", "importance": 1.4821},
    {"word": "gateway", "importance": 1.2093},
    {"word": "timeout", "importance": 1.1154},
    {"word": "post", "importance": 0.8924},
    {"word": "error", "importance": 0.6512}
  ],
  "model_version": "1.0.0"
}
```

---

## Explainability & Guardrails

To prevent the model from blindly acting on out-of-distribution (OOD) queries, adversarial inputs, or ambiguous multi-intent requests:

1. **Linear Feature Attribution (SHAP-equivalent fast explainability)**:
   - Evaluates the dot product between the query's TF-IDF feature weights and the SVM decision boundary hyperplane coefficients.
   - Extracts the top $k$ tokens directly driving the classification decision.
2. **Out-of-Distribution (OOD) Guardrail**:
   - Detects queries with zero recognized enterprise vocabulary tokens (e.g. random text, cooking recipes).
   - Automatically sets `"needs_human_triage": true` with a clear explanation (`Out-of-distribution query: zero recognized enterprise domain vocabulary`).
3. **Uncertainty & Ambiguity Detection**:
   - Calibrated Platt probabilities are compared against a confidence floor ($\theta = 65\%$).
   - Flags low-confidence multi-intent or vague queries for manual review rather than risky automated routing.

### Batch Classification (`POST /api/v1/predict/batch`)

Classify up to 200 tickets simultaneously:

```bash
curl -X POST "http://localhost:8000/api/v1/predict/batch" \
     -H "Content-Type: application/json" \
     -d '{
       "tickets": [
         {"text": "Disputing an incorrect charge on our credit card invoice statement", "ticket_id": "T-1"},
         {"text": "Please cancel my subscription and delete my user account", "ticket_id": "T-2"},
         {"text": "We would like to upgrade our workspace to the enterprise plan", "ticket_id": "T-3"}
       ]
     }'
```

### Latency SLA Benchmark (`GET /api/v1/benchmark`)

Runs 50 automated inferences and returns p50, p95, and p99 latency stats:

```bash
curl http://localhost:8000/api/v1/benchmark
```

```json
{
  "iterations": 50,
  "target_sla_ms": 45.0,
  "sla_met": true,
  "avg_latency_ms": 0.04,
  "p50_latency_ms": 0.04,
  "p95_latency_ms": 0.06,
  "p99_latency_ms": 0.08,
  "samples_per_second": 25000.0
}
```

---

## Docker Deployment

Build and run the containerized inference service:

```bash
# Build the Docker image
docker build -t ticketsense-api:latest .

# Run the container
docker run -d -p 8000:8000 --name ticketsense-service ticketsense-api:latest

# Or using Docker Compose
docker-compose up -d
```

Verify service health:
```bash
curl http://localhost:8000/health
```

---

## Running Automated Tests

Run the test suite covering preprocessing, inference calibration, and FastAPI endpoints:

```bash
pytest tests/ -v
```

Output:
```text
tests/test_api.py::test_root_endpoint PASSED
tests/test_api.py::test_health_check PASSED
tests/test_api.py::test_model_info PASSED
tests/test_api.py::test_predict_ticket_latency_sla PASSED
tests/test_api.py::test_predict_batch_tickets PASSED
tests/test_api.py::test_benchmark_endpoint PASSED
tests/test_api.py::test_interactive_demo_ui PASSED
tests/test_api.py::test_confusion_matrix_image PASSED
tests/test_pipeline.py::test_service_initialization PASSED
tests/test_pipeline.py::test_predict_one_structure PASSED
tests/test_pipeline.py::test_predict_all_six_classes PASSED
tests/test_pipeline.py::test_explainability_and_triage_guardrails PASSED
tests/test_preprocessing.py::test_clean_text_basic PASSED
tests/test_preprocessing.py::test_clean_text_removes_urls_and_emails PASSED
tests/test_preprocessing.py::test_clean_text_empty_and_none PASSED
tests/test_preprocessing.py::test_batch_clean PASSED

============================= 16 passed in 2.96s ==============================
```

---

## Author

**Sarthak Behl**  
AI Engineer & Software Engineer  
[GitHub](https://github.com/Sarthak101) · [LinkedIn](https://linkedin.com/in/sarthakbehl)
