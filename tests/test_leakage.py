"""Hard leakage tests: poisoned future rows must NEVER affect feature outputs."""

import numpy as np
import pandas as pd

from aegis.features import build_event_features
from aegis.ingest import apply_cutoff


def _make_sample_cdms() -> pd.DataFrame:
    rows = []
    for uid, t_list in [("train_1", [5.2, 4.1, 3.0, 2.1, 1.2, 0.3]), ("train_2", [4.8, 3.3, 2.05, 0.9])]:
        for idx, tca in enumerate(t_list):
            rows.append({
                "event_uid": uid,
                "event_id": int(uid.split("_")[1]),
                "split": "train",
                "mission_id": 5,
                "c_object_type": "DEBRIS",
                "time_to_tca": tca,
                "risk": -7.5 + 0.1 * idx,
                "max_risk_estimate": -5.5,
                "max_risk_scaling": 12.0,
                "miss_distance": 5000.0 - 100.0 * idx,
                "relative_speed": 12000.0,
                "relative_position_r": 100.0,
                "relative_position_t": 4000.0,
                "relative_position_n": -300.0,
                "relative_velocity_r": 10.0,
                "relative_velocity_t": -12000.0,
                "relative_velocity_n": 20.0,
                "t_sigma_r": 10.0,
                "t_sigma_t": 200.0 - 10.0 * idx,
                "t_sigma_n": 20.0,
                "t_ct_r": -0.1,
                "t_cn_r": 0.05,
                "t_cn_t": 0.02,
                "c_sigma_r": 50.0,
                "c_sigma_t": 800.0 - 50.0 * idx,
                "c_sigma_n": 60.0,
                "c_ct_r": -0.2,
                "c_cn_r": 0.1,
                "c_cn_t": -0.05,
                "mahalanobis_distance": 15.0,
                "t_span": 8.0,
                "c_span": 2.0,
                "t_j2k_sma": 7000.0,
                "t_obs_available": 20.0,
                "t_obs_used": 18.0,
                "c_obs_available": 15.0,
                "c_obs_used": 14.0,
                "t_actual_od_span": 3.0,
                "c_actual_od_span": 5.0,
                "t_weighted_rms": 0.9,
                "c_weighted_rms": 1.2,
                "c_rcs_estimate": 0.5,
                "c_sigma_rdot": 0.02,
                "F10": 75.0,
                "is_private_target": False,
            })
    return pd.DataFrame(rows)


def test_poisoned_future_row_does_not_change_features():
    clean = _make_sample_cdms()
    f_clean = build_event_features(clean, cutoff_days=2.0, include_physics=True)

    # Poison every future row (< 2.0 days) and inject an extreme future spike + private target row
    poisoned = clean.copy()
    fut_mask = poisoned["time_to_tca"] < 2.0
    poisoned.loc[fut_mask, "risk"] = -0.001
    poisoned.loc[fut_mask, "miss_distance"] = 0.01
    poisoned.loc[fut_mask, "t_sigma_r"] = 99999.0

    extra_poison = poisoned.iloc[[0]].copy()
    extra_poison["time_to_tca"] = 1.9999
    extra_poison["risk"] = -0.1
    extra_poison["is_private_target"] = False

    priv_poison = poisoned.iloc[[0]].copy()
    priv_poison["time_to_tca"] = 2.5  # even if >= 2.0, private target flag must block it
    priv_poison["is_private_target"] = True
    priv_poison["risk"] = -0.01

    poisoned = pd.concat([poisoned, extra_poison, priv_poison], ignore_index=True)
    f_poisoned = build_event_features(poisoned, cutoff_days=2.0, include_physics=True)

    pd.testing.assert_frame_equal(f_clean, f_poisoned)


def test_apply_cutoff_never_retains_lt_2d():
    df = _make_sample_cdms()
    pre = apply_cutoff(df, cutoff_days=2.0)
    assert (pre["time_to_tca"] >= 2.0).all()
    assert pre["last_time_to_tca"].min() >= 2.0 if "last_time_to_tca" in pre else True

    feats = build_event_features(df, cutoff_days=2.0, include_physics=False)
    assert (feats["last_time_to_tca"] >= 2.0).all()
    assert (feats["first_time_to_tca"] >= 2.0).all()
