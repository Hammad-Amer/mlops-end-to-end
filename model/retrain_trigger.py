"""
Auto-retraining orchestrator.

Called by the ingestion loop when any of the following are detected:
  1. Accuracy of the deployed model drops below ACCURACY_THRESHOLD
  2. Significant distribution drift in incoming data
  3. Schema change (feature added or removed)

On a retrain event:
  - Increments retrain_count_total Prometheus counter
  - Logs the reason
  - Trains a new versioned model
  - Calls deploy/deploy.sh to redeploy to AWS (real impl arrives in Phase 3)
  - Sends a Slack notification with reason + new accuracy
"""

import logging
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

# Make sibling packages importable when this module is loaded directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.train import (  # noqa: E402
    ACCURACY_THRESHOLD,
    evaluate_on_dataframe,
    train_model,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

DEPLOY_SCRIPT = PROJECT_ROOT / "deploy" / "deploy.sh"
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "")

# Prometheus metrics — loaded lazily so this works before Phase 4 is built
try:
    from exporter.metrics import MODEL_ACCURACY, RETRAIN_COUNT
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False
    log.info("Prometheus metrics not available — will activate in Phase 4.")


# ---------------------------------------------------------------------------
# Main entrypoint — called by ingestion.py
# ---------------------------------------------------------------------------

def trigger_retraining(reason: str) -> tuple[int, float] | None:
    """
    Run a full retraining cycle: train new model → bump counter → redeploy → notify.
    Returns (version, accuracy) on success, or None on failure.
    """
    log.info("=== Retraining triggered ===")
    log.info("Reason: %s", reason)

    try:
        version, accuracy = train_model(reason=reason)
    except Exception as exc:
        log.error("Training failed: %s", exc)
        return None

    if METRICS_AVAILABLE:
        RETRAIN_COUNT.inc()
        MODEL_ACCURACY.set(accuracy)

    deploy_new_model(version)
    send_slack_notification(reason, version, accuracy)

    log.info("=== Retraining complete: v%d, accuracy=%.4f ===", version, accuracy)
    return version, accuracy


# ---------------------------------------------------------------------------
# Periodic accuracy check — called from ingestion loop after each batch
# ---------------------------------------------------------------------------

def check_accuracy_and_maybe_retrain(batch_df: pd.DataFrame) -> float | None:
    """
    Evaluate the current deployed model against the latest batch.
    If accuracy drops below ACCURACY_THRESHOLD, trigger retraining.
    Returns the measured accuracy, or None if no model is loaded yet.
    """
    accuracy = evaluate_on_dataframe(batch_df)
    if accuracy is None:
        return None

    if METRICS_AVAILABLE:
        MODEL_ACCURACY.set(accuracy)

    log.info("Current model accuracy on latest batch: %.4f", accuracy)

    if accuracy < ACCURACY_THRESHOLD:
        log.warning(
            "Accuracy %.4f below threshold %.2f — triggering retrain.",
            accuracy, ACCURACY_THRESHOLD,
        )
        trigger_retraining(reason=f"accuracy dropped to {accuracy:.4f}")

    return accuracy


# ---------------------------------------------------------------------------
# Redeploy to AWS — full implementation arrives in Phase 3
# ---------------------------------------------------------------------------

def deploy_new_model(version: int) -> None:
    """Invoke deploy/deploy.sh to push the new model to EC2.

    Phase 3 will create deploy.sh. For now, if the script is missing we
    just log and continue — retraining itself still succeeds.
    """
    if not DEPLOY_SCRIPT.exists():
        log.info("deploy/deploy.sh not present yet (Phase 3) — skipping redeploy of v%d.", version)
        return

    try:
        result = subprocess.run(
            ["bash", str(DEPLOY_SCRIPT), f"v{version}"],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode == 0:
            log.info("Deployed model v%d to AWS.", version)
        else:
            log.error("Deploy script failed (exit %d): %s", result.returncode, result.stderr)
    except Exception as exc:
        log.error("Deploy invocation crashed: %s", exc)


# ---------------------------------------------------------------------------
# Slack notification — Alertmanager replaces most alerts in Phase 6,
# but we still want a direct ping when retraining completes successfully.
# ---------------------------------------------------------------------------

def send_slack_notification(reason: str, version: int, accuracy: float) -> None:
    if not SLACK_WEBHOOK_URL:
        log.info("SLACK_WEBHOOK_URL not set — skipping notification (configure in Phase 6).")
        return

    payload = {
        "text": (
            f":arrows_counterclockwise: *Model retrained*\n"
            f"• Reason: {reason}\n"
            f"• New version: v{version}\n"
            f"• Accuracy: {accuracy:.4f}"
        )
    }
    try:
        import requests
        r = requests.post(SLACK_WEBHOOK_URL, json=payload, timeout=10)
        r.raise_for_status()
        log.info("Slack notification sent.")
    except Exception as exc:
        log.error("Slack notification failed: %s", exc)


if __name__ == "__main__":
    # Manual trigger for testing: `python retrain_trigger.py "manual test"`
    test_reason = sys.argv[1] if len(sys.argv) > 1 else "manual_invocation"
    trigger_retraining(test_reason)
