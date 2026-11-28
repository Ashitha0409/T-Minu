"""Unit tests for conformal risk control, probability-dilution detector, and decision engine."""

import numpy as np
import pandas as pd

from aegis.conformal import evaluate_interval_coverage, fit_conformal_risk_control, fit_split_conformal
from aegis.decide import (
    ACTION_ESCALATE,
    ACTION_MANOEUVRE,
    ACTION_NO_MANOEUVRE,
    ACTION_REQUEST_TRACKING,
    ACTION_WAIT,
    DecisionConfig,
    decide_events,
    detect_probability_dilution,
    optimal_stopping_policy_step,
)


def test_dilution_detector_catches_masked_high_risk():
    df = pd.DataFrame([
        {
            "event_uid": "e1",
            "last_risk": -8.5,
            "last_max_risk_estimate": -5.2,
            "comb_pos_sigma_last": 5000.0,
            "last_time_to_tca": 2.1,
            "comb_pos_sigma_rate_per_day": -10.0,
            "comb_pos_sigma_ratio": 0.95,
            "c_obs_used_last": 20.0,
        },
        {
            "event_uid": "e2",
            "last_risk": -12.0,
            "last_max_risk_estimate": -11.0,
            "comb_pos_sigma_last": 200.0,
            "last_time_to_tca": 2.1,
            "comb_pos_sigma_rate_per_day": 0.0,
            "comb_pos_sigma_ratio": 1.0,
            "c_obs_used_last": 25.0,
        },
    ])
    flags = detect_probability_dilution(df)
    assert list(flags) == [True, False]

    dec = decide_events(
        df,
        cal_probs=np.array([0.01, 0.005]),
        pred_final_risk=np.array([-8.5, -12.0]),
        interval_lo=np.array([-9.5, -13.0]),
        interval_hi=np.array([-7.5, -11.0]),
        config=DecisionConfig(cost_ratio=0.05),
    )
    # Even though calibrated prob is low and interval_hi < -6, dilution forces ESCALATE
    assert dec.loc[0, "action"] == ACTION_ESCALATE
    assert dec.loc[1, "action"] == ACTION_NO_MANOEUVRE


def test_conformal_intervals_and_crc_guarantee():
    rng = np.random.default_rng(7)
    y_cal = rng.normal(-8.0, 2.0, size=300)
    y_hat = y_cal + rng.normal(0.0, 0.5, size=300)
    spread = np.full(300, 0.5)

    sc = fit_split_conformal(y_cal, y_hat, spread, alpha=0.10)
    lo, hi = sc.predict_interval(y_hat, spread)
    cov = evaluate_interval_coverage(y_cal, lo, hi)
    assert cov["coverage_all"] >= 0.89

    # CRC on probabilities
    probs = np.linspace(0.0, 1.0, 200)
    y_bin = (probs > 0.7).astype(int)
    crc = fit_conformal_risk_control(probs, y_bin, alpha_fnr=0.10, delta=0.05)
    assert 0.0 < crc.lambda_threshold <= 0.75
    assert crc.cal_empirical_fnr <= 0.10


def test_tracking_and_optimal_stopping_actions():
    df = pd.DataFrame([
        {
            "event_uid": "e_track",
            "last_risk": -6.2,
            "last_max_risk_estimate": -6.1,
            "comb_pos_sigma_last": 800.0,
            "last_time_to_tca": 3.0,
            "comb_pos_sigma_rate_per_day": -200.0,
            "comb_pos_sigma_ratio": 0.65,
            "c_obs_used_last": 10.0,
        },
        {
            "event_uid": "e_burn",
            "last_risk": -4.0,
            "last_max_risk_estimate": -3.5,
            "comb_pos_sigma_last": 150.0,
            "last_time_to_tca": 2.1,
            "comb_pos_sigma_rate_per_day": 0.0,
            "comb_pos_sigma_ratio": 1.0,
            "c_obs_used_last": 30.0,
        },
    ])
    dec = decide_events(
        df,
        cal_probs=np.array([0.08, 0.85]),
        pred_final_risk=np.array([-6.1, -4.1]),
        interval_lo=np.array([-7.2, -5.0]),
        interval_hi=np.array([-5.0, -3.2]),
        config=DecisionConfig(cost_ratio=0.05, enable_tracking_action=True),
    )
    assert dec.loc[0, "action"] == ACTION_REQUEST_TRACKING
    assert dec.loc[1, "action"] == ACTION_MANOEUVRE

    step_wait = optimal_stopping_policy_step(
        calibrated_prob=0.06,
        interval_lo=-7.2,
        interval_hi=-5.2,
        time_to_tca=3.5,
        comb_pos_sigma_rate_per_day=-300.0,
        dilution_flagged=False,
        cost_ratio=0.05,
    )
    assert step_wait["policy_action"] == ACTION_WAIT
