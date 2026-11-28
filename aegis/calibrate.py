"""Step 6: Probability calibration, Brier score, ECE, and reliability diagram."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


@dataclass
class ProbabilityCalibrator:
    method: str
    calibrator: Any

    def predict_proba(self, raw_probs: np.ndarray) -> np.ndarray:
        p = np.asarray(raw_probs, dtype=np.float64)
        p = np.clip(p, 1e-9, 1.0 - 1e-9)
        if self.method == "isotonic":
            out = self.calibrator.predict(p)
        elif self.method == "platt":
            logits = np.log(p / (1.0 - p)).reshape(-1, 1)
            out = self.calibrator.predict_proba(logits)[:, 1]
        else:
            out = p
        return np.clip(np.asarray(out, dtype=np.float64), 1e-6, 1.0 - 1e-6)


def fit_calibrator(
    raw_probs_cal: np.ndarray,
    y_cal: np.ndarray,
    method: str = "auto",
) -> ProbabilityCalibrator:
    """Fit isotonic or Platt scaling on a grouped held-out calibration set."""
    p = np.clip(np.asarray(raw_probs_cal, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    y = np.asarray(y_cal, dtype=int)
    n_pos = int(y.sum())

    chosen = method
    if chosen == "auto":
        # Isotonic needs many positives (~50+) to avoid coarse step ties; Platt preserves smooth ranking
        chosen = "isotonic" if n_pos >= 50 and len(y) >= 500 else "platt"

    if chosen == "isotonic":
        iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
        iso.fit(p, y)
        return ProbabilityCalibrator(method="isotonic", calibrator=iso)

    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1.0, solver="lbfgs")
    lr.fit(logits, y)
    return ProbabilityCalibrator(method="platt", calibrator=lr)


def expected_calibration_error(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, dict[str, list[float]]]:
    """Compute ECE and reliability diagram bin statistics."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    bin_centers: list[float] = []
    bin_pred: list[float] = []
    bin_true: list[float] = []
    bin_counts: list[int] = []

    n = len(y)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        bin_centers.append(float(0.5 * (lo + hi)))
        bin_counts.append(cnt)
        if cnt == 0:
            bin_pred.append(float("nan"))
            bin_true.append(float("nan"))
        else:
            mp = float(p[mask].mean())
            mt = float(y[mask].mean())
            bin_pred.append(mp)
            bin_true.append(mt)
            ece += (cnt / max(n, 1)) * abs(mt - mp)

    return float(ece), {
        "bin_centers": bin_centers,
        "bin_pred": bin_pred,
        "bin_true": bin_true,
        "bin_counts": bin_counts,
    }


def calibration_summary(
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Return Brier, ECE, and reliability curves before and after calibration."""
    ece_before, rel_before = expected_calibration_error(raw_probs, y_true, n_bins=n_bins)
    ece_after, rel_after = expected_calibration_error(cal_probs, y_true, n_bins=n_bins)
    return {
        "brier_before": float(brier_score_loss(y_true, raw_probs)),
        "brier_after": float(brier_score_loss(y_true, cal_probs)),
        "ece_before": ece_before,
        "ece_after": ece_after,
        "reliability_before": rel_before,
        "reliability_after": rel_after,
    }
