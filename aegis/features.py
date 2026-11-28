"""Step 4: Leak-free per-event feature builder from CDM histories up to cutoff."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from aegis.ingest import DANGEROUS_THRESHOLD, DEFAULT_CUTOFF_DAYS, apply_cutoff
from aegis.physics import compute_cdm_physics_batch

OBJECT_TYPE_MAP: dict[str, int] = {
    "DEBRIS": 0,
    "UNKNOWN": 1,
    "PAYLOAD": 2,
    "ROCKET BODY": 3,
    "TBA": 4,
}

FEATURE_FAMILIES: dict[str, list[str]] = {
    "risk_level": [
        "last_risk", "first_risk", "max_risk", "min_risk", "mean_risk", "std_risk",
        "last_is_floor_minus30", "frac_floor_minus30",
        "last_max_risk_estimate", "last_max_risk_scaling",
        "dilution_gap_last", "dilution_gap_max",
    ],
    "dynamics": [
        "risk_slope_all", "risk_slope_last3", "risk_delta_last_first", "risk_delta_last2",
        "risk_volatility", "n_crossings_minus6", "ever_ge_minus6", "last_ge_minus6", "ever_ge_minus5",
    ],
    "uncertainty_collapse": [
        "t_sigma_r_last", "t_sigma_t_last", "t_sigma_n_last",
        "c_sigma_r_last", "c_sigma_t_last", "c_sigma_n_last",
        "t_sigma_r_ratio", "t_sigma_t_ratio", "t_sigma_n_ratio",
        "c_sigma_r_ratio", "c_sigma_t_ratio", "c_sigma_n_ratio",
        "t_sigma_r_rate_per_day", "t_sigma_t_rate_per_day", "t_sigma_n_rate_per_day",
        "c_sigma_r_rate_per_day", "c_sigma_t_rate_per_day", "c_sigma_n_rate_per_day",
        "comb_pos_sigma_last", "comb_pos_sigma_first", "comb_pos_sigma_ratio",
        "comb_pos_sigma_rate_per_day",
        "last_mahalanobis_distance", "mahalanobis_delta",
    ],
    "geometry": [
        "last_miss_distance", "min_miss_distance", "miss_distance_delta", "miss_distance_slope",
        "last_relative_speed", "rel_pos_r_last", "rel_pos_t_last", "rel_pos_n_last",
        "rel_vel_r_last", "rel_vel_t_last", "rel_vel_n_last",
    ],
    "history_shape": [
        "n_cdms", "time_span_covered", "last_time_to_tca", "first_time_to_tca",
        "mean_cdm_gap", "cutoff_days",
    ],
    "od_quality": [
        "c_object_type_code", "t_span", "c_span", "hard_body_radius",
        "t_obs_used_last", "c_obs_used_last", "t_obs_ratio_last", "c_obs_ratio_last",
        "t_actual_od_span_last", "c_actual_od_span_last",
        "t_weighted_rms_last", "c_weighted_rms_last", "c_rcs_estimate_last",
        "c_rcs_missing", "c_sigma_missing", "od_vel_missing", "space_weather_missing",
    ],
    "physics": [
        "physics_log10_pc_last", "physics_log10_pc_max", "physics_minus_reported_last",
        "physics_valid",
    ],
}


def _safe_slope(t_vals: np.ndarray, y_vals: np.ndarray) -> float:
    """Linear slope of y vs forward time (-time_to_tca), returning 0.0 if <2 valid points."""
    mask = np.isfinite(t_vals) & np.isfinite(y_vals)
    if mask.sum() < 2:
        return 0.0
    x = -t_vals[mask]
    y = y_vals[mask]
    dx = x - x.mean()
    denom = float(np.dot(dx, dx))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(dx, y - y.mean()) / denom)


def _safe_ratio(last_val: float, first_val: float) -> float:
    if not (np.isfinite(last_val) and np.isfinite(first_val)) or first_val <= 1e-12:
        return np.nan
    return float(last_val / first_val)


def _safe_rate(last_val: float, first_val: float, span_days: float) -> float:
    if not (np.isfinite(last_val) and np.isfinite(first_val)) or span_days <= 1e-6:
        return 0.0
    return float((last_val - first_val) / span_days)


def get_feature_columns(
    include_physics: bool = True,
    include_mission_id: bool = False,
    exclude_families: Sequence[str] = (),
) -> list[str]:
    """Return ordered list of feature columns respecting family toggles."""
    cols: list[str] = []
    for fam, fcols in FEATURE_FAMILIES.items():
        if fam in exclude_families:
            continue
        if fam == "physics" and not include_physics:
            continue
        cols.extend(fcols)
    if include_mission_id:
        cols.append("mission_id")
    return cols


def build_event_features(
    cdms_df: pd.DataFrame,
    cutoff_days: float = DEFAULT_CUTOFF_DAYS,
    threshold: float = DANGEROUS_THRESHOLD,
    include_physics: bool = True,
    include_mission_id: bool = False,
) -> pd.DataFrame:
    """Compute per-event features strictly from CDMs with time_to_tca >= cutoff_days."""
    pre = apply_cutoff(cdms_df, cutoff_days=cutoff_days)
    if pre.empty:
        return pd.DataFrame()

    if include_physics:
        phys_pc, phys_valid = compute_cdm_physics_batch(pre)
        pre = pre.copy()
        pre["_phys_log10_pc"] = phys_pc
        pre["_phys_valid"] = phys_valid

    rows: list[dict] = []
    for uid, g in pre.groupby("event_uid", sort=False):
        # `apply_cutoff` already sorted descending by time_to_tca (oldest -> newest)
        t = g["time_to_tca"].to_numpy(dtype=np.float64)
        r = g["risk"].to_numpy(dtype=np.float64)
        n = len(g)

        first = g.iloc[0]
        last = g.iloc[-1]
        span_days = float(max(t[0] - t[-1], 0.0))

        # Threshold crossings
        above = r >= threshold
        crossings = int(np.sum(above[1:] != above[:-1])) if n > 1 else 0
        diffs_r = np.diff(r)
        vol_r = float(np.std(diffs_r)) if len(diffs_r) > 0 else 0.0

        # Combined position sigma magnitude
        sig_cols_t = ["t_sigma_r", "t_sigma_t", "t_sigma_n"]
        sig_cols_c = ["c_sigma_r", "c_sigma_t", "c_sigma_n"]
        t_sig_sq = np.sum(g[sig_cols_t].to_numpy(dtype=np.float64) ** 2, axis=1)
        c_sig_sq = np.sum(g[sig_cols_c].to_numpy(dtype=np.float64) ** 2, axis=1)
        comb_sig = np.sqrt(t_sig_sq + c_sig_sq)
        comb_first = float(comb_sig[0]) if np.isfinite(comb_sig[0]) else np.nan
        comb_last = float(comb_sig[-1]) if np.isfinite(comb_sig[-1]) else np.nan

        miss = g["miss_distance"].to_numpy(dtype=np.float64)
        mah = g["mahalanobis_distance"].to_numpy(dtype=np.float64) if "mahalanobis_distance" in g else np.full(n, np.nan)

        max_risk_est = g["max_risk_estimate"].to_numpy(dtype=np.float64) if "max_risk_estimate" in g else np.full(n, np.nan)
        dil_gap = max_risk_est - r

        t_obs_avail = float(last["t_obs_available"]) if np.isfinite(last.get("t_obs_available", np.nan)) else np.nan
        c_obs_avail = float(last["c_obs_available"]) if np.isfinite(last.get("c_obs_available", np.nan)) else np.nan
        t_obs_used = float(last["t_obs_used"]) if np.isfinite(last.get("t_obs_used", np.nan)) else np.nan
        c_obs_used = float(last["c_obs_used"]) if np.isfinite(last.get("c_obs_used", np.nan)) else np.nan

        t_span_val = float(last["t_span"]) if np.isfinite(last.get("t_span", np.nan)) else 2.0
        c_span_val = float(last["c_span"]) if np.isfinite(last.get("c_span", np.nan)) else 2.0

        rec: dict = {
            "event_uid": uid,
            # Risk level
            "last_risk": float(r[-1]),
            "first_risk": float(r[0]),
            "max_risk": float(np.nanmax(r)),
            "min_risk": float(np.nanmin(r)),
            "mean_risk": float(np.nanmean(r)),
            "std_risk": float(np.nanstd(r)) if n > 1 else 0.0,
            "last_is_floor_minus30": float(r[-1] <= -29.99),
            "frac_floor_minus30": float(np.mean(r <= -29.99)),
            "last_max_risk_estimate": float(max_risk_est[-1]) if np.isfinite(max_risk_est[-1]) else np.nan,
            "last_max_risk_scaling": float(last["max_risk_scaling"]) if np.isfinite(last.get("max_risk_scaling", np.nan)) else np.nan,
            "dilution_gap_last": float(dil_gap[-1]) if np.isfinite(dil_gap[-1]) else np.nan,
            "dilution_gap_max": float(np.nanmax(dil_gap)) if np.isfinite(dil_gap).any() else np.nan,
            # Risk dynamics
            "risk_slope_all": _safe_slope(t, r),
            "risk_slope_last3": _safe_slope(t[-3:], r[-3:]) if n >= 2 else 0.0,
            "risk_delta_last_first": float(r[-1] - r[0]),
            "risk_delta_last2": float(r[-1] - r[-2]) if n >= 2 else 0.0,
            "risk_volatility": vol_r,
            "n_crossings_minus6": float(crossings),
            "ever_ge_minus6": float(np.any(r >= threshold)),
            "last_ge_minus6": float(r[-1] >= threshold),
            "ever_ge_minus5": float(np.any(r >= -5.0)),
            # Uncertainty collapse
            "comb_pos_sigma_last": comb_last,
            "comb_pos_sigma_first": comb_first,
            "comb_pos_sigma_ratio": _safe_ratio(comb_last, comb_first),
            "comb_pos_sigma_rate_per_day": _safe_rate(comb_last, comb_first, span_days),
            "last_mahalanobis_distance": float(mah[-1]) if np.isfinite(mah[-1]) else np.nan,
            "mahalanobis_delta": float(mah[-1] - mah[0]) if (n >= 2 and np.isfinite(mah[-1]) and np.isfinite(mah[0])) else 0.0,
            # Geometry
            "last_miss_distance": float(miss[-1]),
            "min_miss_distance": float(np.nanmin(miss)),
            "miss_distance_delta": float(miss[-1] - miss[0]),
            "miss_distance_slope": _safe_slope(t, miss),
            "last_relative_speed": float(last["relative_speed"]),
            "rel_pos_r_last": float(last["relative_position_r"]),
            "rel_pos_t_last": float(last["relative_position_t"]),
            "rel_pos_n_last": float(last["relative_position_n"]),
            "rel_vel_r_last": float(last["relative_velocity_r"]),
            "rel_vel_t_last": float(last["relative_velocity_t"]),
            "rel_vel_n_last": float(last["relative_velocity_n"]),
            # History shape
            "n_cdms": float(n),
            "time_span_covered": span_days,
            "last_time_to_tca": float(t[-1]),
            "first_time_to_tca": float(t[0]),
            "mean_cdm_gap": float(span_days / (n - 1)) if n > 1 else 0.0,
            "cutoff_days": float(cutoff_days),
            # Object & OD quality
            "c_object_type_code": float(OBJECT_TYPE_MAP.get(str(last.get("c_object_type", "UNKNOWN")), 1)),
            "t_span": t_span_val,
            "c_span": c_span_val,
            "hard_body_radius": 0.5 * (t_span_val + c_span_val),
            "t_obs_used_last": t_obs_used,
            "c_obs_used_last": c_obs_used,
            "t_obs_ratio_last": float(t_obs_used / t_obs_avail) if (np.isfinite(t_obs_used) and np.isfinite(t_obs_avail) and t_obs_avail > 0) else np.nan,
            "c_obs_ratio_last": float(c_obs_used / c_obs_avail) if (np.isfinite(c_obs_used) and np.isfinite(c_obs_avail) and c_obs_avail > 0) else np.nan,
            "t_actual_od_span_last": float(last["t_actual_od_span"]) if np.isfinite(last.get("t_actual_od_span", np.nan)) else np.nan,
            "c_actual_od_span_last": float(last["c_actual_od_span"]) if np.isfinite(last.get("c_actual_od_span", np.nan)) else np.nan,
            "t_weighted_rms_last": float(last["t_weighted_rms"]) if np.isfinite(last.get("t_weighted_rms", np.nan)) else np.nan,
            "c_weighted_rms_last": float(last["c_weighted_rms"]) if np.isfinite(last.get("c_weighted_rms", np.nan)) else np.nan,
            "c_rcs_estimate_last": float(last["c_rcs_estimate"]) if np.isfinite(last.get("c_rcs_estimate", np.nan)) else np.nan,
            "c_rcs_missing": float(not np.isfinite(last.get("c_rcs_estimate", np.nan))),
            "c_sigma_missing": float(not np.isfinite(last.get("c_sigma_r", np.nan))),
            "od_vel_missing": float(not np.isfinite(last.get("c_sigma_rdot", np.nan))),
            "space_weather_missing": float(not np.isfinite(last.get("F10", np.nan))),
        }

        for prefix in ("t", "c"):
            for ax in ("r", "t", "n"):
                col = f"{prefix}_sigma_{ax}"
                v_first = float(first[col]) if np.isfinite(first[col]) else np.nan
                v_last = float(last[col]) if np.isfinite(last[col]) else np.nan
                rec[f"{col}_last"] = v_last
                rec[f"{col}_ratio"] = _safe_ratio(v_last, v_first)
                rec[f"{col}_rate_per_day"] = _safe_rate(v_last, v_first, span_days)

        if include_physics:
            p_arr = g["_phys_log10_pc"].to_numpy(dtype=np.float64)
            p_last = float(p_arr[-1]) if np.isfinite(p_arr[-1]) else np.nan
            p_max = float(np.nanmax(p_arr)) if np.isfinite(p_arr).any() else np.nan
            rec["physics_log10_pc_last"] = p_last
            rec["physics_log10_pc_max"] = p_max
            rec["physics_minus_reported_last"] = float(p_last - r[-1]) if np.isfinite(p_last) else np.nan
            rec["physics_valid"] = float(bool(last["_phys_valid"]))

        if include_mission_id:
            rec["mission_id"] = float(last["mission_id"]) if np.isfinite(last.get("mission_id", np.nan)) else -1.0

        rows.append(rec)

    return pd.DataFrame(rows)


def build_multi_cutoff_features(
    cdms_df: pd.DataFrame,
    cutoffs: Sequence[float] = (2.0, 3.0, 4.0, 5.0),
    include_physics: bool = True,
    include_mission_id: bool = False,
) -> pd.DataFrame:
    """Build stacked training/analysis feature rows across multiple lead-time cutoffs."""
    frames = []
    for c in cutoffs:
        f = build_event_features(
            cdms_df,
            cutoff_days=float(c),
            include_physics=include_physics,
            include_mission_id=include_mission_id,
        )
        if not f.empty:
            frames.append(f)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
