"""
Model training script.

Trains a binary classifier until validation accuracy >= ACCURACY_THRESHOLD,
retrying with different hyperparameter configurations across iterations.
If the threshold is not reached within MAX_ITERATIONS, logs a warning and
proceeds with the best model found.

Models are saved with auto-incrementing version: model_v1.pkl, model_v2.pkl, ...
Metadata (current version, accuracy) is written to model_metadata.json so the
Prometheus exporter can read live values.
"""

import json
import logging
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config (override via environment variables)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = Path(os.getenv("DATA_PATH", str(PROJECT_ROOT / "data" / "records.csv")))
MODEL_DIR = PROJECT_ROOT / "model"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

ACCURACY_THRESHOLD = float(os.getenv("ACCURACY_THRESHOLD", "0.80"))
MAX_ITERATIONS = int(os.getenv("MAX_TRAIN_ITERATIONS", "5"))
RANDOM_STATE = 42

# Each iteration tries a progressively richer model until threshold is hit.
HYPERPARAM_GRID = [
    {"n_estimators": 100, "max_depth": None},
    {"n_estimators": 200, "max_depth": 10},
    {"n_estimators": 300, "max_depth": 15},
    {"n_estimators": 500, "max_depth": 20, "min_samples_split": 2},
    {"n_estimators": 800, "max_depth": None, "min_samples_leaf": 1},
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load training data from CSV. Raises if file missing or empty."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training data not found at {DATA_PATH}. Run ingestion.py first."
        )
    df = pd.read_csv(DATA_PATH)
    if df.empty or "label" not in df.columns:
        raise ValueError("Training data is empty or missing 'label' column.")
    X = df.drop(columns=["label"])
    y = df["label"]
    return X, y


# ---------------------------------------------------------------------------
# Versioning
# ---------------------------------------------------------------------------

def next_model_version() -> int:
    """Return the next unused model version number."""
    existing = list(MODEL_DIR.glob("model_v*.pkl"))
    if not existing:
        return 1
    versions = [int(p.stem.replace("model_v", "")) for p in existing]
    return max(versions) + 1


def current_model_version() -> int | None:
    """Return the highest existing model version, or None if no models saved."""
    existing = list(MODEL_DIR.glob("model_v*.pkl"))
    if not existing:
        return None
    return max(int(p.stem.replace("model_v", "")) for p in existing)


def load_latest_model():
    """Load the most recent model. Used by the serving layer (Phase 3)."""
    version = current_model_version()
    if version is None:
        return None
    return joblib.load(MODEL_DIR / f"model_v{version}.pkl")


# ---------------------------------------------------------------------------
# Metadata (consumed by Prometheus exporter in Phase 4)
# ---------------------------------------------------------------------------

def save_metadata(version: int, accuracy: float, hit_threshold: bool, reason: str = "initial") -> None:
    meta = {
        "version": version,
        "accuracy": round(float(accuracy), 4),
        "hit_threshold": hit_threshold,
        "threshold": ACCURACY_THRESHOLD,
        "trigger_reason": reason,
        "model_path": str(MODEL_DIR / f"model_v{version}.pkl"),
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(meta, f, indent=2)


def load_metadata() -> dict | None:
    if not METADATA_PATH.exists():
        return None
    with open(METADATA_PATH) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(reason: str = "initial") -> tuple[int, float]:
    """
    Train iteratively until validation accuracy >= ACCURACY_THRESHOLD or
    MAX_ITERATIONS is exhausted. Saves model_v{N}.pkl + metadata.

    Returns (version, accuracy).
    """
    X, y = load_data()

    # Stratified split when both classes are present
    stratify = y if y.nunique() > 1 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify
    )

    best_model = None
    best_accuracy = 0.0
    iterations_to_try = HYPERPARAM_GRID[:MAX_ITERATIONS]

    for i, params in enumerate(iterations_to_try, start=1):
        model = RandomForestClassifier(random_state=RANDOM_STATE, **params)
        model.fit(X_train, y_train)
        acc = accuracy_score(y_val, model.predict(X_val))
        log.info("Iteration %d params=%s accuracy=%.4f", i, params, acc)

        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model

        if acc >= ACCURACY_THRESHOLD:
            log.info("Accuracy threshold %.2f reached on iteration %d.",
                     ACCURACY_THRESHOLD, i)
            break

    hit_threshold = best_accuracy >= ACCURACY_THRESHOLD
    if not hit_threshold:
        log.warning(
            "Could not reach %.2f accuracy in %d iterations. "
            "Best achieved: %.4f. Proceeding with best model.",
            ACCURACY_THRESHOLD, len(iterations_to_try), best_accuracy,
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    version = next_model_version()
    model_path = MODEL_DIR / f"model_v{version}.pkl"
    joblib.dump(best_model, model_path)
    save_metadata(version, best_accuracy, hit_threshold, reason)
    log.info("Saved model_v%d.pkl (accuracy=%.4f)", version, best_accuracy)

    return version, best_accuracy


# ---------------------------------------------------------------------------
# Evaluation against fresh data (used by auto-retrain accuracy check)
# ---------------------------------------------------------------------------

def evaluate_on_dataframe(df: pd.DataFrame) -> float | None:
    """
    Evaluate the latest deployed model against a labelled DataFrame.
    Returns accuracy in [0, 1], or None if no model exists yet or columns mismatch.
    """
    model = load_latest_model()
    if model is None:
        return None
    if "label" not in df.columns:
        return None

    feature_cols = [c for c in df.columns if c != "label"]
    try:
        expected_n = model.n_features_in_
        if len(feature_cols) != expected_n:
            log.warning(
                "Feature count mismatch (model expects %d, got %d) — schema changed.",
                expected_n, len(feature_cols),
            )
            return None
        preds = model.predict(df[feature_cols])
        return float(accuracy_score(df["label"], preds))
    except Exception as exc:
        log.error("Evaluation failed: %s", exc)
        return None


if __name__ == "__main__":
    train_model(reason="manual_invocation")
