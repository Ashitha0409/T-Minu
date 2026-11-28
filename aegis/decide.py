"""Decision engine: cost-sensitive 3/4-way decisions, dilution detector, tracking action, optimal stopping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

ACTION_MANOEUVRE = "MANOEUVRE"
ACTION_NO_MANOEUVRE = "NO_MANOEUVRE"
ACTION_ESCALATE = "ESCALATE"
ACTION_REQUEST_TRACKING = "REQUEST_TRACKING"
ACTION_WAIT = "WAIT_FOR_NEXT_CDM"


@dataclass
class DecisionConfig:
    risk_threshold: float = -6.0
    cost_ratio: float = 0.05  # M / L
    # Band around cost_ratio for Tier-1 fallback when conformal is disabled
    escalate_band: float = 0.02
    # Probability dilution detector thresholds (Standout #3)
    dilution_max_risk_thresh: float = -6.0
    dilution_gap_thresh: float = 1.5
    dilution_min_sigma_m: float = 1000.0
    # Request-more-tracking thresholds (Standout #4)
    enable_tracking_action: bool = True
    min_lead_time_for_tracking: float = 2.4
    min_shrinkage_rate_for_tracking: float = 50.0  # meters/day combined sigma drop
    # Optional Conformal Risk Control floor (Standout #2)
    crc_prob_floor: float | None = None


def detect_probability_dilution(
    df_features: pd.DataFrame,
    risk_threshold: float = -6.0,
    gap_thresh: float = 1.5,
    min_sigma_m: float = 1000.0,
) -> np.ndarray:
    """Flag events where low reported Pc is caused by large position uncertainty (dilution).

    Condition:
    - latest reported risk < risk_threshold (looks 'safe' at first glance)
    - max_risk_estimate >= risk_threshold (scaled covariance puts peak Pc in dangerous regime)
    - dilution gap (max_risk_estimate - last_risk) >= gap_thresh
    - combined position sigma >= min_sigma_m (genuinely large ellipsoid)
    """
    last_r = df_features["last_risk"].to_numpy(dtype=np.float64)
    max_est = df_features["last_max_risk_estimate"].to_numpy(dtype=np.float64)
    comb_sig = df_features["comb_pos_sigma_last"].to_numpy(dtype=np.float64)
    gap = max_est - last_r

    valid = np.isfinite(last_r) & np.isfinite(max_est) & np.isfinite(comb_sig)
    flagged = (
        valid
        & (last_r < risk_threshold)
        & (max_est >= risk_threshold)
        & (gap >= gap_thresh)
        & (comb_sig >= min_sigma_m)
    )
    return flagged


def detect_tracking_beneficial(
    df_features: pd.DataFrame,
    min_lead_time: float = 2.4,
    min_shrinkage_rate: float = 50.0,
) -> np.ndarray:
    """Identify uncertain events where one more tracking pass is likely to collapse covariance."""
    t_last = df_features["last_time_to_tca"].to_numpy(dtype=np.float64)
    # Negative rate_per_day means sigma is shrinking over time
    rate = df_features["comb_pos_sigma_rate_per_day"].to_numpy(dtype=np.float64)
    ratio = df_features["comb_pos_sigma_ratio"].to_numpy(dtype=np.float64)
    c_obs = df_features["c_obs_used_last"].to_numpy(dtype=np.float64)

    shrinking = (np.isfinite(rate) & (rate <= -min_shrinkage_rate)) | (
        np.isfinite(ratio) & (ratio < 0.85)
    )
    low_obs = np.isfinite(c_obs) & (c_obs <= 15.0)
    has_time = np.isfinite(t_last) & (t_last >= min_lead_time)
    return has_time & (shrinking | low_obs)


def decide_events(
    df_features: pd.DataFrame,
    cal_probs: np.ndarray,
    pred_final_risk: np.ndarray,
    interval_lo: np.ndarray | None = None,
    interval_hi: np.ndarray | None = None,
    config: DecisionConfig | None = None,
    use_conformal: bool = True,
    use_dilution_guard: bool = True,
) -> pd.DataFrame:
    """Compute per-event action, confidence label, dilution flag, and expected cost."""
    cfg = config or DecisionConfig()
    n = len(df_features)
    probs = np.asarray(cal_probs, dtype=np.float64)
    y_hat = np.asarray(pred_final_risk, dtype=np.float64)

    if interval_lo is None or interval_hi is None or not use_conformal:
        lo = y_hat.copy()
        hi = y_hat.copy()
    else:
        lo = np.asarray(interval_lo, dtype=np.float64)
        hi = np.asarray(interval_hi, dtype=np.float64)

    dilution_flagged = (
        detect_probability_dilution(
            df_features,
            risk_threshold=cfg.dilution_max_risk_thresh,
            gap_thresh=cfg.dilution_gap_thresh,
            min_sigma_m=cfg.dilution_min_sigma_m,
        )
        if use_dilution_guard
        else np.zeros(n, dtype=bool)
    )
    tracking_helpful = (
        detect_tracking_beneficial(
            df_features,
            min_lead_time=cfg.min_lead_time_for_tracking,
            min_shrinkage_rate=cfg.min_shrinkage_rate_for_tracking,
        )
        if cfg.enable_tracking_action
        else np.zeros(n, dtype=bool)
    )

    eff_threshold = cfg.cost_ratio
    if cfg.crc_prob_floor is not None:
        eff_threshold = min(eff_threshold, cfg.crc_prob_floor)

    actions: list[str] = []
    confidences: list[str] = []
    reasons: list[str] = []

    for i in range(n):
        p = float(probs[i])
        r_lo = float(lo[i])
        r_hi = float(hi[i])
        dil = bool(dilution_flagged[i])
        trk = bool(tracking_helpful[i])

        if use_conformal and interval_lo is not None and interval_hi is not None:
            # Conformal interval + cost threshold + dilution guard
            if r_lo >= cfg.risk_threshold or p >= max(0.5, cfg.cost_ratio * 2.0):
                actions.append(ACTION_MANOEUVRE)
                confidences.append("HIGH" if r_lo >= cfg.risk_threshold else "MEDIUM")
                reasons.append("Expected collision loss exceeds manoeuvre cost; interval above threshold.")
            elif r_hi < cfg.risk_threshold and p < eff_threshold and not dil:
                actions.append(ACTION_NO_MANOEUVRE)
                confidences.append("HIGH")
                reasons.append("Even pessimistic interval bound is safe and calibrated risk is below threshold.")
            else:
                if trk and not dil and p < max(0.25, cfg.cost_ratio * 1.5):
                    actions.append(ACTION_REQUEST_TRACKING)
                    confidences.append("UNCERTAIN")
                    reasons.append(
                        "Uncertain interval with rapid sigma collapse and lead time >= 2.4d; "
                        "one more tracking pass likely resolves alarm."
                    )
                else:
                    actions.append(ACTION_ESCALATE)
                    confidences.append("LOW_DILUTION" if dil else "UNCERTAIN")
                    reasons.append(
                        "Probability dilution detected (large covariance masks high max_risk_estimate)."
                        if dil
                        else "Conformal interval straddles -6 threshold or exceeds miss-rate floor; escalate."
                    )
        else:
            # Tier-1 probability band mode
            if p >= eff_threshold + cfg.escalate_band:
                actions.append(ACTION_MANOEUVRE)
                confidences.append("HIGH")
                reasons.append("Calibrated probability exceeds decision threshold.")
            elif p < max(0.0, eff_threshold - cfg.escalate_band) and not dil:
                actions.append(ACTION_NO_MANOEUVRE)
                confidences.append("HIGH")
                reasons.append("Calibrated probability safely below decision threshold.")
            else:
                actions.append(ACTION_ESCALATE)
                confidences.append("LOW_DILUTION" if dil else "UNCERTAIN")
                reasons.append(
                    "Probability dilution flag." if dil else "Probability inside uncertainty band around threshold."
                )

    out = pd.DataFrame({
        "event_uid": df_features["event_uid"].values,
        "action": actions,
        "calibrated_prob": probs,
        "forecast_final_risk": y_hat,
        "interval_lo": lo,
        "interval_hi": hi,
        "confidence": confidences,
        "dilution_flagged": dilution_flagged,
        "tracking_recommended": tracking_helpful,
        "reason": reasons,
        # Binary burn flag for cost/recall accounting against baseline (manoeuvre or escalated->acted)
        "binary_alert": [a != ACTION_NO_MANOEUVRE for a in actions],
        "binary_manoeuvre": [a == ACTION_MANOEUVRE for a in actions],
    })
    return out


def expected_cost_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    cost_ratios: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute normalized expected cost E[cost]/L = M/L * P(manoeuvre) + P(missed_dangerous) across M/L."""
    if cost_ratios is None:
        cost_ratios = np.geomspace(0.002, 0.40, 25)
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    n = len(y)

    rows = []
    for r in cost_ratios:
        pred_pos = p >= r
        fp = int(np.sum(pred_pos & (y == 0)))
        tp = int(np.sum(pred_pos & (y == 1)))
        fn = int(np.sum((~pred_pos) & (y == 1)))
        manoeuvres = tp + fp
        norm_cost = (r * manoeuvres + fn) / max(n, 1)
        # Net benefit = TP/N - (r / (1 - r)) * FP/N (Vickers & Elkin decision-curve analysis)
        odds = r / max(1.0 - r, 1e-6)
        net_benefit = (tp / max(n, 1)) - odds * (fp / max(n, 1))
        recall = tp / max(tp + fn, 1)
        rows.append({
            "cost_ratio": float(r),
            "manoeuvres": manoeuvres,
            "unnecessary_manoeuvres": fp,
            "missed_dangerous": fn,
            "recall": float(recall),
            "expected_cost_norm": float(norm_cost),
            "net_benefit": float(net_benefit),
        })
    return pd.DataFrame(rows)


def optimal_stopping_policy_step(
    calibrated_prob: float,
    interval_lo: float,
    interval_hi: float,
    time_to_tca: float,
    comb_pos_sigma_rate_per_day: float,
    dilution_flagged: bool,
    cost_ratio: float = 0.05,
    risk_threshold: float = -6.0,
    cutoff_days: float = 2.0,
    wait_penalty_per_day: float = 0.003,
) -> dict[str, Any]:
    """Sequential CDM-by-CDM optimal stopping rule: ACT_NOW, WAIT, or DISMISS.

    Compares immediate terminal costs:
    - Cost(MANOEUVRE_NOW) = cost_ratio (normalized by L=1)
    - Cost(DISMISS) = calibrated_prob (if not dilution-flagged and hi < threshold)
    - Value of waiting one CDM step (~0.33-0.5 days): expected reduction in unnecessary
      manoeuvres if sigma collapse resolves uncertainty, minus `wait_penalty` as TCA nears cutoff.
    """
    margin_days = max(0.0, float(time_to_tca) - cutoff_days)
    # Immediate action costs (normalized by collision loss L = 1)
    cost_act = float(cost_ratio)
    cost_dismiss = float(calibrated_prob) if not dilution_flagged else float(max(calibrated_prob, cost_ratio * 2.0))

    # At or near cutoff (< 2.15d), waiting is no longer feasible
    if margin_days < 0.15:
        if interval_lo >= risk_threshold or calibrated_prob >= cost_ratio:
            action = ACTION_MANOEUVRE
        elif interval_hi < risk_threshold and calibrated_prob < cost_ratio and not dilution_flagged:
            action = ACTION_NO_MANOEUVRE
        else:
            action = ACTION_ESCALATE
        return {
            "policy_action": action,
            "margin_days": margin_days,
            "cost_act": cost_act,
            "cost_dismiss": cost_dismiss,
            "cost_wait": float("inf"),
        }

    # Estimate probability that waiting resolves an uncertain alarm harmlessly:
    # Higher when sigma is actively shrinking and calibrated_prob is moderate (< 0.5)
    shrinking = max(0.0, -float(comb_pos_sigma_rate_per_day)) if np.isfinite(comb_pos_sigma_rate_per_day) else 0.0
    shrink_bonus = min(0.35, 0.15 + 0.20 * min(1.0, shrinking / 500.0))

    # Expected cost if we commit now: min(cost_act, cost_dismiss)
    # Expected cost if we wait: discounted future uncertainty + waiting urgency penalty
    urgency_penalty = wait_penalty_per_day / max(margin_days, 0.15)
    if interval_lo >= risk_threshold or calibrated_prob >= max(0.35, 3.0 * cost_ratio):
        # Clear threat -> waiting doesn't help, act now
        cost_wait = cost_act + urgency_penalty
    elif interval_hi < risk_threshold and calibrated_prob < 0.5 * cost_ratio and not dilution_flagged:
        # Clear safe -> dismiss now, no need to wait
        cost_wait = cost_dismiss + urgency_penalty
    else:
        # Ambiguous zone -> waiting avoids premature manoeuvre if uncertainty resolves
        expected_future_cost = calibrated_prob * cost_act + (1.0 - calibrated_prob) * (1.0 - shrink_bonus) * cost_act
        # If diluted, waiting for extra tracking is especially valuable unless very near cutoff
        if dilution_flagged:
            expected_future_cost *= 0.75
        cost_wait = expected_future_cost + urgency_penalty

    best_immediate = ACTION_MANOEUVRE if cost_act <= cost_dismiss else ACTION_NO_MANOEUVRE
    best_immediate_cost = min(cost_act, cost_dismiss)

    # For clearly ambiguous or diluted events with margin > 0.15d, wait if cheaper than acting/dismissing blindly
    if cost_wait < best_immediate_cost or (dilution_flagged and margin_days >= 0.4 and calibrated_prob < 0.35):
        policy_action = ACTION_WAIT
    else:
        policy_action = best_immediate

    return {
        "policy_action": policy_action,
        "margin_days": round(margin_days, 4),
        "cost_act": round(cost_act, 6),
        "cost_dismiss": round(cost_dismiss, 6),
        "cost_wait": round(float(cost_wait), 6),
    }
