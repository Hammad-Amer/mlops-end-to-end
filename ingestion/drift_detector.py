import numpy as np
import pandas as pd


class DriftDetector:
    """Detects distribution drift by comparing feature statistics to a baseline."""

    def __init__(self, threshold: float = 2.0):
        # threshold: how many baseline std-devs a new mean must shift to count as drift
        self.threshold = threshold
        self.baseline_stats: dict = {}  # {feature: {"mean": float, "std": float}}

    def set_baseline(self, df: pd.DataFrame) -> None:
        """Record mean and std for each numeric feature from the first good batch."""
        self.baseline_stats = {}
        for col in df.select_dtypes(include=[np.number]).columns:
            self.baseline_stats[col] = {
                "mean": df[col].mean(),
                "std": df[col].std(),
            }

    def has_baseline(self) -> bool:
        return len(self.baseline_stats) > 0

    def detect(self, df: pd.DataFrame) -> tuple[bool, list[str]]:
        """
        Compare current batch stats to baseline.
        Returns (drift_detected, list_of_drifted_features).
        """
        if not self.has_baseline():
            return False, []

        drifted = []
        for col in df.select_dtypes(include=[np.number]).columns:
            if col not in self.baseline_stats:
                continue
            baseline_mean = self.baseline_stats[col]["mean"]
            baseline_std = self.baseline_stats[col]["std"]

            if baseline_std == 0:
                # avoid division by zero for constant features
                continue

            current_mean = df[col].mean()
            shift = abs(current_mean - baseline_mean) / baseline_std
            if shift > self.threshold:
                drifted.append(col)

        return len(drifted) > 0, drifted
