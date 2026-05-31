"""
Phase 4 — Prometheus metrics registry.

All 8 required metric objects are defined here and imported by:
  - ingestion/ingestion.py
  - model/retrain_trigger.py
  - serving/app.py
"""

from prometheus_client import Counter, Gauge, Histogram

MODEL_ACCURACY = Gauge(
    "model_accuracy",
    "Validation accuracy of the currently deployed model",
)

RECORDS_PROCESSED = Counter(
    "records_processed_total",
    "Total number of data records ingested from the API",
)

RETRAIN_COUNT = Counter(
    "retrain_count_total",
    "Total number of model retraining events triggered",
)

DISTRIBUTION_DRIFT_DETECTED = Gauge(
    "distribution_drift_detected",
    "1 if distribution drift was detected in the latest batch, 0 otherwise",
)

FEATURE_ADDED = Counter(
    "feature_added",
    "Number of features added (schema change events)",
)

FEATURE_REMOVED = Counter(
    "feature_removed",
    "Number of features removed (schema change events)",
)

DATALAKE_UNAVAILABLE = Counter(
    "datalake_unavailable",
    "Number of times the data lake API returned 503 or was unreachable",
)

RESPONSE_DELAY = Histogram(
    "response_delay_seconds",
    "Latency of POST /predict requests in seconds",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)
