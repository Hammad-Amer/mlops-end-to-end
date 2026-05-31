import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from ingestion.drift_detector import DriftDetector


def test_drift_detected():
    detector = DriftDetector(threshold=2.0)
    baseline = pd.DataFrame({
        "f0": np.random.normal(0, 1, 100),
        "f1": np.random.normal(0, 1, 100),
    })
    detector.set_baseline(baseline)
    shifted = pd.DataFrame({
        "f0": np.random.normal(100, 1, 50),
        "f1": np.random.normal(100, 1, 50),
    })
    drifted, cols = detector.detect(shifted)
    assert drifted is True
    assert len(cols) > 0


def test_no_drift():
    detector = DriftDetector(threshold=2.0)
    baseline = pd.DataFrame({
        "f0": np.random.normal(0, 1, 200),
        "f1": np.random.normal(0, 1, 200),
    })
    detector.set_baseline(baseline)
    similar = pd.DataFrame({
        "f0": np.random.normal(0, 1, 50),
        "f1": np.random.normal(0, 1, 50),
    })
    drifted, cols = detector.detect(similar)
    assert drifted is False


def test_no_baseline_returns_false():
    detector = DriftDetector()
    df = pd.DataFrame({"f0": [1.0, 2.0], "f1": [3.0, 4.0]})
    drifted, cols = detector.detect(df)
    assert drifted is False
    assert cols == []
