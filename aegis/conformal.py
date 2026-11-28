"""Split conformal intervals for final risk + Conformal Risk Control (miss-rate control)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import binom


@dataclass
class SplitConformalInterval:
    alpha: float
    q_hat: float
    spread_floor: float
    normalized: bool
    n_cal: int
    caveat: str = (
        "Conformal intervals assume exchangeability between calibration and deployment events; "
        "new missions or tracking regimes may cause approximate rather than exact coverage."
    )

    def predict_interval(
        self,
        y_hat: np.ndarray,
        spread_hat: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(y_hat, dtype=np.float64)
        if self.normalized and spread_hat is not None:
            s = np.maximum(np.asarray(spread_hat, dtype=np.float64), self.spread_floor)
        else:
            s = np.ones_like(y)
        half = self.q_hat * s
        lo = np.clip(y - half, -30.0, 0.0)
        hi = np.clip(y + half, -30.0, 0.0)
        return lo, hi


def fit_split_conformal(
    y_cal: np.ndarray,
    y_hat_cal: np.ndarray,
    spread_cal: np.ndarray | None = None,
    alpha: float = 0.10,
    spread_floor: float = 0.25,
) -> SplitConformalInterval:
    """Fit (optionally normalized) split conformal prediction intervals on held-out cal set."""
    y = np.asarray(y_cal, dtype=np.float64)
    yh = np.asarray(y_hat_cal, dtype=np.float64)
    n = len(y)
    if n == 0:
        raise ValueError("Calibration set must be non-empty.")

    normalized = spread_cal is not None
    if normalized:
        s = np.maximum(np.asarray(spread_cal, dtype=np.float64), spread_floor)
        scores = np.abs(y - yh) / s
    else:
        scores = np.abs(y - yh)

    # Finite-sample conformal quantile ceil((n+1)*(1-alpha)) / n
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    q_hat = float(np.quantile(scores, level, method="higher" if hasattr(np, "quantile") else "linear"))
    return SplitConformalInterval(
        alpha=alpha,
        q_hat=q_hat,
        spread_floor=spread_floor,
        normalized=normalized,
        n_cal=n,
    )


def evaluate_interval_coverage(
    y_true: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    dangerous_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute overall and dangerous-only empirical coverage and interval widths."""
    y = np.asarray(y_true, dtype=np.float64)
    lo_a = np.asarray(lo, dtype=np.float64)
    hi_a = np.asarray(hi, dtype=np.float64)
    covered = (y >= lo_a) & (y <= hi_a)
    widths = hi_a - lo_a

    res: dict[str, float] = {
        "coverage_all": float(np.mean(covered)),
        "mean_width_all": float(np.mean(widths)),
        "median_width_all": float(np.median(widths)),
    }
    if dangerous_mask is not None:
        dm = np.asarray(dangerous_mask, dtype=bool)
        if dm.any():
            res["coverage_dangerous"] = float(np.mean(covered[dm]))
            res["mean_width_dangerous"] = float(np.mean(widths[dm]))
            res["n_dangerous"] = int(dm.sum())
        else:
            res["coverage_dangerous"] = float("nan")
            res["mean_width_dangerous"] = float("nan")
            res["n_dangerous"] = 0
    return res


@dataclass
class ConformalRiskControlResult:
    lambda_threshold: float
    alpha_target: float
    delta_confidence: float
    cal_empirical_fnr: float
    cal_unconditional_miss_rate: float
    cal_n_total: int
    cal_n_positives: int
    method: str
    statement: str


def fit_conformal_risk_control(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    alpha_fnr: float = 0.10,
    delta: float = 0.05,
    alpha_uncond: float | None = None,
) -> ConformalRiskControlResult:
    """Select probability threshold with finite-sample miss-rate guarantees.

    Supports two rigorous guarantees:
    1) Conditional FNR / Learn-Then-Test (Clopper-Pearson binomial bound on the n_+
       positive calibration events): finds largest lambda such that the (1 - delta)
       upper confidence bound on FNR = P(p_hat < lambda | Y = 1) is <= alpha_fnr.
       Invariant to base-rate shift between train (0.8%) and test (6.9%).
    2) Unconditional CRC (Angelopoulos et al. 2024): if `alpha_uncond` is passed,
       finds largest lambda such that (sum I[Y=1, p_hat < lambda] + 1) / (n + 1) <= alpha_uncond.
    """
    p = np.asarray(cal_probs, dtype=np.float64)
    y = np.asarray(cal_y, dtype=int)
    pos_probs = np.sort(p[y == 1])
    n_pos = len(pos_probs)
    n_total = len(y)

    # Candidate thresholds from calibration probabilities (plus safe floor)
    candidates = np.unique(np.concatenate([[1e-5], np.sort(p)]))

    if alpha_uncond is not None:
        # Unconditional CRC: (misses + 1) / (n_total + 1) <= alpha_uncond
        chosen_lam = float(candidates[0])
        for lam in candidates:
            misses = int(np.sum((y == 1) & (p < lam)))
            if (misses + 1) / (n_total + 1) <= alpha_uncond:
                chosen_lam = float(lam)
        misses_chosen = int(np.sum((y == 1) & (p < chosen_lam)))
        fnr_emp = float(misses_chosen / max(n_pos, 1))
        uncond_emp = float(misses_chosen / max(n_total, 1))
        return ConformalRiskControlResult(
            lambda_threshold=chosen_lam,
            alpha_target=alpha_uncond,
            delta_confidence=0.0,
            cal_empirical_fnr=fnr_emp,
            cal_unconditional_miss_rate=uncond_emp,
            cal_n_total=n_total,
            cal_n_positives=n_pos,
            method="conformal_risk_control_unconditional",
            statement=(
                f"Under exchangeability, expected unconditional missed-dangerous-event rate "
                f"<= {alpha_uncond:.3f} (threshold p >= {chosen_lam:.4f})."
            ),
        )

    # Conditional FNR control via exact binomial upper confidence bound (LTT on positives)
    chosen_lam = float(candidates[0])
    if n_pos > 0:
        for lam in candidates:
            misses = int(np.sum(pos_probs < lam))
            # Exact Clopper-Pearson one-sided upper bound at confidence (1 - delta):
            # P(Binomial(n_pos, ucb) <= misses) = delta
            if misses >= n_pos:
                ucb = 1.0
            else:
                # 1 - binom.cdf(misses, n_pos, ucb) == 1 - delta -> sf
                # Solve via beta.ppf(1 - delta, misses + 1, n_pos - misses)
                from scipy.stats import beta as beta_dist

                ucb = float(beta_dist.ppf(1.0 - delta, misses + 1, n_pos - misses))
            if ucb <= alpha_fnr:
                chosen_lam = float(lam)
            else:
                # As lam grows, misses is non-decreasing so ucb only increases
                break

    misses_chosen = int(np.sum((y == 1) & (p < chosen_lam)))
    fnr_emp = float(misses_chosen / max(n_pos, 1))
    uncond_emp = float(misses_chosen / max(n_total, 1))
    conf_pct = int(round((1.0 - delta) * 100))
    return ConformalRiskControlResult(
        lambda_threshold=chosen_lam,
        alpha_target=alpha_fnr,
        delta_confidence=delta,
        cal_empirical_fnr=fnr_emp,
        cal_unconditional_miss_rate=uncond_emp,
        cal_n_total=n_total,
        cal_n_positives=n_pos,
        method="ltt_conditional_fnr",
        statement=(
            f"At {conf_pct}% confidence under exchangeability of positives (n+={n_pos}), "
            f"conditional missed-dangerous-event rate <= {alpha_fnr:.2f} at threshold p >= {chosen_lam:.4f}."
        ),
    )
