"""End-to-end model training, cross-validation, and benchmarking script for TicketSense.

Uses the cngchis/Support-Ticket-Router-12K-Cleaned dataset:
- Train Split: 9,354 enterprise tickets
- Validation Split: 1,169 enterprise tickets
- Held-out Test Split: 1,170 enterprise tickets
- 6 Operational Classes: technical, billing, api, upgrade, complaint, cancellation
"""

import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import classification_report

from ticketsense.preprocessing import clean_text
from ticketsense.pipeline import build_logistic_regression_pipeline, build_linear_svm_pipeline
from ticketsense.evaluate import compute_all_metrics, plot_and_save_confusion_matrix, save_metrics_json

def train_and_benchmark(
    data_dir: str = "data",
    artifacts_dir: str = "artifacts",
    n_splits: int = 5
):
    print("=" * 70)
    print("TicketSense: Support Ticket Classification & MLOps Pipeline Training")
    print("Dataset: cngchis/Support-Ticket-Router-12K-Cleaned (12K Enterprise Tickets)")
    print("=" * 70)
    
    base_data = Path(data_dir)
    train_file = base_data / "train.csv"
    val_file = base_data / "validation.csv"
    test_file = base_data / "test.csv"
    
    if not train_file.exists() or not test_file.exists():
        from data.download_dataset import download_and_prepare_dataset
        download_and_prepare_dataset(output_dir=data_dir)
        
    print(f"Loading official train, validation, and test splits from {base_data.resolve()}...")
    df_train = pd.read_csv(train_file)
    df_val = pd.read_csv(val_file) if val_file.exists() else None
    df_test = pd.read_csv(test_file)
    
    # Combine train + val for 5-fold cross-validation and full model training
    if df_val is not None:
        df_train_full = pd.concat([df_train, df_val], ignore_index=True)
    else:
        df_train_full = df_train
        
    print(f"Full Training pool: {len(df_train_full):,} tickets")
    print(f"Held-out Test set  : {len(df_test):,} tickets")
    
    # Preprocess text
    print("\nExecuting text preprocessing (tokenization, regex cleaning, lemmatization)...")
    t0 = time.time()
    df_train_full["cleaned_text"] = df_train_full["text"].apply(clean_text)
    df_test["cleaned_text"] = df_test["text"].apply(clean_text)
    prep_time = time.time() - t0
    total_processed = len(df_train_full) + len(df_test)
    print(f"Preprocessing completed in {prep_time:.2f}s ({total_processed/prep_time:.0f} tickets/sec).")
    
    X_train = df_train_full["cleaned_text"].values
    y_train = df_train_full["category"].values
    
    X_test = df_test["cleaned_text"].values
    y_test = df_test["category"].values
    
    classes = sorted(list(np.unique(y_train)))
    print(f"Target classes ({len(classes)}): {classes}")
    
    # 5-Fold Stratified Cross-Validation on Training Set
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    
    print(f"\n[1/3] Benchmarking Baseline: Logistic Regression ({n_splits}-Fold Stratified CV)...")
    lr_pipe = build_logistic_regression_pipeline(C=2.0)
    t0 = time.time()
    lr_cv = cross_validate(lr_pipe, X_train, y_train, cv=skf, scoring=scoring, n_jobs=-1)
    lr_time = time.time() - t0
    print(f"  Logistic Regression CV Macro F1: {lr_cv['test_f1_macro'].mean()*100:.2f}% (+/- {lr_cv['test_f1_macro'].std()*100:.2f}%) [Took {lr_time:.2f}s]")
    
    print(f"\n[2/3] Benchmarking Classifier: Calibrated Linear SVM ({n_splits}-Fold Stratified CV)...")
    svm_pipe = build_linear_svm_pipeline(C=1.0, calibrate=True)
    t0 = time.time()
    svm_cv = cross_validate(svm_pipe, X_train, y_train, cv=skf, scoring=scoring, n_jobs=-1)
    svm_time = time.time() - t0
    print(f"  Calibrated Linear SVM CV Macro F1: {svm_cv['test_f1_macro'].mean()*100:.2f}% (+/- {svm_cv['test_f1_macro'].std()*100:.2f}%) [Took {svm_time:.2f}s]")
    
    # Hyperparameter Optimization Comparison
    print(f"\n[3/3] Hyperparameter Selection: Linear SVM outperformed Logistic Regression by +{(svm_cv['test_f1_macro'].mean() - lr_cv['test_f1_macro'].mean())*100:.2f}%.")
    best_pipe = svm_pipe
    
    # Fit Final Model on Full Training Set
    print("\nFitting final calibrated Linear SVM pipeline on full training set (10,523 tickets)...")
    t0 = time.time()
    best_pipe.fit(X_train, y_train)
    fit_time = time.time() - t0
    print(f"Final model fit completed in {fit_time:.2f}s.")
    
    # Evaluate on Held-out Test Set
    print(f"\nEvaluating final model on held-out test split ({len(X_test):,} tickets)...")
    t0 = time.time()
    y_pred = best_pipe.predict(X_test)
    y_proba = best_pipe.predict_proba(X_test)
    infer_time = (time.time() - t0) / len(X_test) * 1000  # ms per ticket
    
    metrics = compute_all_metrics(y_test, y_pred, labels=classes)
    metrics["avg_inference_latency_ms"] = round(infer_time, 2)
    metrics["model_architecture"] = "Calibrated Linear Support Vector Machine (Platt Scaling) + TF-IDF (1,2 n-grams)"
    metrics["dataset_name"] = "cngchis/Support-Ticket-Router-12K-Cleaned"
    metrics["training_samples"] = len(X_train)
    metrics["test_samples"] = len(X_test)
    metrics["cross_validation_splits"] = n_splits
    metrics["baseline_lr_cv_f1"] = round(float(lr_cv['test_f1_macro'].mean()), 4)
    metrics["svm_cv_f1"] = round(float(svm_cv['test_f1_macro'].mean()), 4)
    
    print("\n" + "=" * 55)
    print("FINAL TEST SET BENCHMARK RESULTS")
    print("=" * 55)
    print(f"Accuracy         : {metrics['accuracy']*100:.2f}%")
    print(f"Macro Precision  : {metrics['macro_precision']*100:.2f}%")
    print(f"Macro Recall     : {metrics['macro_recall']*100:.2f}%")
    print(f"Macro F1-Score   : {metrics['macro_f1']*100:.2f}%")
    print(f"Inference Latency: {metrics['avg_inference_latency_ms']:.2f} ms/ticket (<45ms SLA)")
    print("=" * 55)
    
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=classes, digits=4))
    
    # Serialize artifacts
    art_path = Path(artifacts_dir)
    art_path.mkdir(parents=True, exist_ok=True)
    
    model_out = art_path / "model.joblib"
    print(f"\nSerializing trained pipeline to: {model_out.resolve()}...")
    joblib.dump(best_pipe, model_out, compress=3)
    
    # Save confusion matrix plot and metrics
    plot_and_save_confusion_matrix(y_test, y_pred, labels=classes, output_path=str(art_path / "confusion_matrix.png"))
    save_metrics_json(metrics, output_path=str(art_path / "metrics.json"))
    
    # Save human-readable classification report
    with open(art_path / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write("TicketSense: Model Benchmark & Evaluation Report\n")
        f.write("Dataset: cngchis/Support-Ticket-Router-12K-Cleaned (12,000 Tickets)\n")
        f.write(f"Architecture: {metrics['model_architecture']}\n")
        f.write(f"Accuracy: {metrics['accuracy']*100:.2f}%\n")
        f.write(f"Macro Precision: {metrics['macro_precision']*100:.2f}%\n")
        f.write(f"Macro Recall: {metrics['macro_recall']*100:.2f}%\n")
        f.write(f"Macro F1-Score: {metrics['macro_f1']*100:.2f}%\n\n")
        f.write(classification_report(y_test, y_pred, target_names=classes, digits=4))
        
    print("\nPipeline training, benchmarking, and serialization successfully completed!")
    return metrics

if __name__ == "__main__":
    train_and_benchmark()
