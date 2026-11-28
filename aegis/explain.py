"""SHAP feature attribution helper with plain-English operational labels."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

FEATURE_PLAIN_NAMES: dict[str, str] = {
    "last_risk": "Latest CDM log10(Pc) before cutoff",
    "first_risk": "First CDM log10(Pc)",
    "max_risk": "Peak pre-cutoff log10(Pc)",
    "min_risk": "Minimum pre-cutoff log10(Pc)",
    "mean_risk": "Mean pre-cutoff log10(Pc)",
    "std_risk": "Risk dispersion across CDMs",
    "last_is_floor_minus30": "Latest CDM at -30 floor",
    "frac_floor_minus30": "Fraction of CDMs at -30 floor",
    "last_max_risk_estimate": "Maximum covariance-scaled risk estimate",
    "last_max_risk_scaling": "Covariance scaling factor for max risk",
    "dilution_gap_last": "Probability-dilution gap (max_risk_estimate - last_risk)",
    "dilution_gap_max": "Peak probability-dilution gap",
    "risk_slope_all": "Overall log10(Pc) trend slope",
    "risk_slope_last3": "Recent 3-CDM log10(Pc) slope",
    "risk_delta_last_first": "Net change in log10(Pc) since first CDM",
    "risk_delta_last2": "Latest step change in log10(Pc)",
    "risk_volatility": "Step-to-step log10(Pc) volatility",
    "n_crossings_minus6": "Threshold (-6) crossings count",
    "ever_ge_minus6": "Ever reached >= -6 before cutoff",
    "last_ge_minus6": "Latest CDM >= -6 before cutoff",
    "ever_ge_minus5": "Ever reached >= -5 before cutoff",
    "comb_pos_sigma_last": "Combined position uncertainty magnitude [m]",
    "comb_pos_sigma_first": "Initial combined position uncertainty [m]",
    "comb_pos_sigma_ratio": "Uncertainty collapse ratio (last / first sigma)",
    "comb_pos_sigma_rate_per_day": "Combined sigma shrinkage rate [m/day]",
    "last_mahalanobis_distance": "Latest Mahalanobis miss distance",
    "mahalanobis_delta": "Change in Mahalanobis distance",
    "last_miss_distance": "Latest predicted miss distance [m]",
    "min_miss_distance": "Minimum miss distance [m]",
    "miss_distance_delta": "Net change in miss distance [m]",
    "miss_distance_slope": "Miss distance trend [m/day]",
    "last_relative_speed": "Relative encounter speed [m/s]",
    "n_cdms": "Number of pre-cutoff CDMs",
    "time_span_covered": "Tracking window covered [days]",
    "last_time_to_tca": "Lead time of latest CDM [days]",
    "first_time_to_tca": "Lead time of first CDM [days]",
    "mean_cdm_gap": "Mean time between CDMs [days]",
    "hard_body_radius": "Combined hard-body radius [m]",
    "t_obs_used_last": "Target orbit-determination observations used",
    "c_obs_used_last": "Chaser orbit-determination observations used",
    "t_weighted_rms_last": "Target OD weighted RMS",
    "c_weighted_rms_last": "Chaser OD weighted RMS",
    "physics_log10_pc_last": "Physics-recomputed 2D log10(Pc)",
    "physics_log10_pc_max": "Peak physics-recomputed 2D log10(Pc)",
    "physics_minus_reported_last": "Physics Pc minus reported risk",
}


class EventExplainer:
    def __init__(self, clf: Any, reg: Any, feature_cols: list[str], model_version: str) -> None:
        self.clf = clf
        self.reg = reg
        self.feature_cols = feature_cols
        self.model_version = model_version
        self.clf_explainer = shap.TreeExplainer(clf)
        self.reg_explainer = shap.TreeExplainer(reg)

    def explain_row(self, X_row: pd.DataFrame, top_k: int = 6) -> dict[str, Any]:
        """Return top-k SHAP drivers for both danger classifier and risk regressor."""
        X_in = X_row[self.feature_cols]
        sv_clf = self.clf_explainer.shap_values(X_in)
        if isinstance(sv_clf, list):
            sv_clf = sv_clf[1]
        sv_clf_arr = np.asarray(sv_clf, dtype=float).reshape(-1)

        sv_reg_arr = np.asarray(self.reg_explainer.shap_values(X_in), dtype=float).reshape(-1)

        vals = X_in.iloc[0].to_numpy(dtype=float)
        idx_clf = np.argsort(-np.abs(sv_clf_arr))[:top_k]
        idx_reg = np.argsort(-np.abs(sv_reg_arr))[:top_k]

        def _fmt(indices: np.ndarray, shap_arr: np.ndarray) -> list[dict[str, Any]]:
            out = []
            for idx in indices:
                fname = self.feature_cols[int(idx)]
                fval = float(vals[int(idx)]) if np.isfinite(vals[int(idx)]) else None
                out.append({
                    "feature": fname,
                    "plain_name": FEATURE_PLAIN_NAMES.get(fname, fname.replace("_", " ")),
                    "feature_value": round(fval, 5) if fval is not None else None,
                    "shap_value": round(float(shap_arr[int(idx)]), 5),
                    "direction": "increases_risk" if shap_arr[int(idx)] > 0 else "decreases_risk",
                })
            return out

        return {
            "model_version": self.model_version,
            "top_classifier_drivers": _fmt(idx_clf, sv_clf_arr),
            "top_regressor_drivers": _fmt(idx_reg, sv_reg_arr),
        }
