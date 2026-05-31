"""
Data ingestion service.
Polls http://149.40.228.124:6500/records on a configurable interval,
detects schema changes and distribution drift, and triggers retraining
when needed.

Actual API response format:
  [{"features": [float, ...], "label": int}, ...]

Schema is tracked as the list of column names derived from feature count:
  ["feature_0", "feature_1", ..., "label"]
Schema change = feature array length changes between calls.
"""

import csv
import logging
import os
import time
from pathlib import Path

import pandas as pd
import requests

try:
    from ingestion.drift_detector import DriftDetector
except ImportError:
    from drift_detector import DriftDetector

# ---------------------------------------------------------------------------
# Config (override via environment variables)
# ---------------------------------------------------------------------------
API_URL = "http://149.40.228.124:6500/records"
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL_SECONDS", "30"))
# Anchor data path to project root (parent of this file's directory)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = Path(os.getenv("DATA_PATH", str(PROJECT_ROOT / "data" / "records.csv")))
RETRAIN_RECORD_THRESHOLD = int(os.getenv("RETRAIN_RECORD_THRESHOLD", "200"))
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "2.0"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prometheus metrics (loaded lazily — only available when serving layer runs)
# ---------------------------------------------------------------------------
try:
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from exporter.metrics import (
        DATALAKE_UNAVAILABLE,
        DISTRIBUTION_DRIFT_DETECTED,
        FEATURE_ADDED,
        FEATURE_REMOVED,
        RECORDS_PROCESSED,
    )
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False
    log.warning("Prometheus metrics not available — running without exporter.")


def _inc(counter, value: int = 1) -> None:
    if METRICS_AVAILABLE and counter is not None:
        counter.inc(value)


def _set_gauge(gauge, value: float) -> None:
    if METRICS_AVAILABLE and gauge is not None:
        gauge.set(value)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def parse_batch(raw: list[dict]) -> tuple[list[str], list[dict]]:
    """
    Convert raw API records into (schema, rows).
    schema = ["feature_0", "feature_1", ..., "label"]
    rows   = list of dicts matching that schema.
    """
    if not raw:
        return [], []

    n_features = len(raw[0]["features"])
    schema = [f"feature_{i}" for i in range(n_features)] + ["label"]

    rows = []
    for item in raw:
        row = {f"feature_{i}": v for i, v in enumerate(item["features"])}
        row["label"] = item["label"]
        rows.append(row)

    return schema, rows


# ---------------------------------------------------------------------------
# Schema change detection
# ---------------------------------------------------------------------------

def detect_schema_changes(
    previous: list[str] | None,
    current: list[str],
) -> tuple[list[str], list[str]]:
    """Return (added_features, removed_features) between two schema snapshots."""
    if previous is None:
        return [], []
    prev_set = set(previous)
    curr_set = set(current)
    return sorted(curr_set - prev_set), sorted(prev_set - curr_set)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def save_batch(rows: list[dict], schema: list[str]) -> int:
    """Append records to CSV, writing headers only on first write."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not DATA_PATH.exists()

    with open(DATA_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=schema, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)

    return len(rows)


def load_all_data() -> pd.DataFrame | None:
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH)
    return df if not df.empty else None


# ---------------------------------------------------------------------------
# Retraining trigger
# ---------------------------------------------------------------------------

def _trigger_retrain(reason: str) -> None:
    log.info("Triggering retraining — reason: %s", reason)
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from model.retrain_trigger import trigger_retraining
        trigger_retraining(reason=reason)
    except Exception as exc:
        log.error("Retraining trigger failed: %s", exc)


# ---------------------------------------------------------------------------
# Main ingestion loop
# ---------------------------------------------------------------------------

def run_ingestion_loop() -> None:
    drift_detector = DriftDetector(threshold=DRIFT_THRESHOLD)
    previous_schema: list[str] | None = None
    total_new_records = 0

    log.info("Ingestion loop started — polling %s every %ds", API_URL, POLL_INTERVAL)

    while True:
        try:
            response = requests.get(API_URL, timeout=15)

            if response.status_code == 503:
                log.warning("API returned 503 — data source unavailable.")
                _inc(DATALAKE_UNAVAILABLE if METRICS_AVAILABLE else None)
                time.sleep(POLL_INTERVAL)
                continue

            response.raise_for_status()
            raw = response.json()

        except requests.exceptions.RequestException as exc:
            log.error("Request failed: %s", exc)
            _inc(DATALAKE_UNAVAILABLE if METRICS_AVAILABLE else None)
            time.sleep(POLL_INTERVAL)
            continue

        schema, rows = parse_batch(raw)
        if not rows:
            log.warning("Empty batch received, skipping.")
            time.sleep(POLL_INTERVAL)
            continue

        # -- Schema change detection -----------------------------------------
        added, removed = detect_schema_changes(previous_schema, schema)

        if added:
            log.warning("Schema change — features ADDED: %s", added)
            _inc(FEATURE_ADDED if METRICS_AVAILABLE else None, len(added))
            _trigger_retrain(f"features added: {added}")

        if removed:
            log.warning("Schema change — features REMOVED: %s", removed)
            _inc(FEATURE_REMOVED if METRICS_AVAILABLE else None, len(removed))
            _trigger_retrain(f"features removed: {removed}")

        previous_schema = schema

        # -- Persist ---------------------------------------------------------
        saved = save_batch(rows, schema)
        total_new_records += saved
        _inc(RECORDS_PROCESSED if METRICS_AVAILABLE else None, saved)
        log.info("Saved %d records (session total: %d)", saved, total_new_records)

        # -- Drift detection -------------------------------------------------
        df = load_all_data()
        if df is not None:
            feature_cols = [c for c in df.columns if c != "label"]
            if not drift_detector.has_baseline():
                drift_detector.set_baseline(df[feature_cols])
                log.info("Drift baseline established (%d rows).", len(df))
            else:
                batch_df = pd.DataFrame(rows)[feature_cols] if feature_cols else pd.DataFrame()
                if not batch_df.empty:
                    drifted, drifted_cols = drift_detector.detect(batch_df)
                    if drifted:
                        log.warning("Distribution drift detected: %s", drifted_cols)
                        _set_gauge(DISTRIBUTION_DRIFT_DETECTED if METRICS_AVAILABLE else None, 1.0)
                        _trigger_retrain(f"distribution drift in: {drifted_cols}")
                    else:
                        _set_gauge(DISTRIBUTION_DRIFT_DETECTED if METRICS_AVAILABLE else None, 0.0)

        # -- Accuracy check on the deployed model ----------------------------
        # PDF Phase 2 requires retraining when accuracy drops below 0.80.
        # We evaluate the latest model against this batch (which is labelled).
        try:
            from model.retrain_trigger import check_accuracy_and_maybe_retrain
            check_accuracy_and_maybe_retrain(pd.DataFrame(rows))
        except Exception as exc:
            log.debug("Accuracy check skipped: %s", exc)

        # -- Volume-based retrain trigger ------------------------------------
        if total_new_records >= RETRAIN_RECORD_THRESHOLD:
            log.info("Retrain threshold reached (%d records).", total_new_records)
            _trigger_retrain(f"new data volume threshold ({total_new_records} records)")
            total_new_records = 0

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    run_ingestion_loop()
