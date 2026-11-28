"""Step 3, 5, 6: Baseline A/B, LightGBM classifier + regressor + spread, calibration, conformal."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from aegis.calibrate import ProbabilityCalibrator, calibration_summary, fit_calibrator
from aegis.conformal import (
    ConformalRiskControlResult,
    SplitConformalInterval,
    evaluate_interval_coverage,
    fit_conformal_risk_control,
    fit_split_conformal,
)
from aegis.features import build_event_features, build_multi_cutoff_features, get_feature_columns
from aegis.ingest import DANGEROUS_THRESHOLD, DEFAULT_CUTOFF_DAYS, INTERIM_DIR, RESULTS_DIR
from aegis.splits import make_grouped_train_val_cal_split

MODEL_VERSION = "aegis-lgbm-v1.0"
PROCESSED_DIR = Path("data/processed")


@dataclass
class BaselineModel:
    offset: float = 0.0
    prob_calibrator: LogisticRegression | None = None

    def fit(self, X_df: pd.DataFrame, y_risk: np.ndarray, y_bin: np.ndarray) -> "BaselineModel":
        last_r = X_df["last_risk"].to_numpy(dtype=np.float64)
        self.offset = float(np.mean(y_risk - last_r))
        lr = LogisticRegression(C=1.0, solver="lbfgs")
        lr.fit(last_r.reshape(-1, 1), y_bin)
        self.prob_calibrator = lr
        return self

    def predict(self, X_df: pd.DataFrame, threshold: float = DANGEROUS_THRESHOLD) -> dict[str, np.ndarray]:
        last_r = X_df["last_risk"].to_numpy(dtype=np.float64)
        pred_a_bin = (last_r >= threshold).astype(int)
        pred_b_risk = np.clip(last_r + self.offset, -30.0, 0.0)
        pred_b_bin = (pred_b_risk >= threshold).astype(int)
        probs = (
            self.prob_calibrator.predict_proba(last_r.reshape(-1, 1))[:, 1]
            if self.prob_calibrator is not None
            else (last_r >= threshold).astype(float)
        )
        return {
            "baseline_a_risk": last_r,
            "baseline_a_bin": pred_a_bin,
            "baseline_a_prob": probs,
            "baseline_b_risk": pred_b_risk,
            "baseline_b_bin": pred_b_bin,
        }


@dataclass
class AegisModelBundle:
    model_version: str
    feature_cols: list[str]
    clf: lgb.LGBMClassifier
    reg: lgb.LGBMRegressor
    spread_reg: lgb.LGBMRegressor
    calibrator: ProbabilityCalibrator
    conformal_interval: SplitConformalInterval
    crc_result: ConformalRiskControlResult
    baseline: BaselineModel
    use_class_weight: bool
    include_physics: bool
    include_mission_id: bool
    augmented: bool
    default_cost_ratio: float


def _fit_lgb_pair(
    X_tr: pd.DataFrame,
    y_bin_tr: np.ndarray,
    y_risk_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_bin_val: np.ndarray,
    y_risk_val: np.ndarray,
    use_class_weight: bool = True,
    seed: int = 42,
) -> tuple[lgb.LGBMClassifier, lgb.LGBMRegressor, lgb.LGBMRegressor]:
    n_pos = max(int(y_bin_tr.sum()), 1)
    n_neg = max(int(len(y_bin_tr) - n_pos), 1)
    spw = float(n_neg / n_pos) if use_class_weight else 1.0

    clf = lgb.LGBMClassifier(
        n_estimators=800,
        learning_rate=0.03,
        num_leaves=23,
        min_child_samples=35,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        scale_pos_weight=spw,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(
        X_tr,
        y_bin_tr,
        eval_set=[(X_val, y_bin_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    reg = lgb.LGBMRegressor(
        n_estimators=800,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    # Weight non-floor / near-danger events higher so the -30 floor does not pull dangerous predictions down
    reg_weights = 1.0 + 3.0 * (y_risk_tr > -15.0) + 6.0 * (y_risk_tr >= DANGEROUS_THRESHOLD)
    val_weights = 1.0 + 3.0 * (y_risk_val > -15.0) + 6.0 * (y_risk_val >= DANGEROUS_THRESHOLD)
    reg.fit(
        X_tr,
        y_risk_tr,
        sample_weight=reg_weights,
        eval_set=[(X_val, y_risk_val)],
        eval_sample_weight=[val_weights],
        eval_metric="l2",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    # Spread regressor trained on validation absolute residuals (out-of-sample wrt reg!)
    # Then split conformal quantile is calibrated separately on `cal`.
    val_resid = np.abs(y_risk_val - reg.predict(X_val))
    spread_reg = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    spread_reg.fit(X_val, val_resid)
    return clf, reg, spread_reg


def train_aegis_pipeline(
    cdms_df: pd.DataFrame,
    events_df: pd.DataFrame,
    include_physics: bool = True,
    include_mission_id: bool = False,
    use_class_weight: bool = False,
    augment_cutoffs: tuple[float, ...] | None = None,
    exclude_families: tuple[str, ...] = (),
    seed: int = 42,
    alpha_conformal: float = 0.10,
    alpha_fnr: float = 0.25,
    precomputed_feats_t2: pd.DataFrame | None = None,
) -> tuple[AegisModelBundle, dict[str, pd.DataFrame], dict[str, Any]]:
    """Train baseline, classifier, regressor, spread estimator, calibrator, and conformal layers."""
    split_events = make_grouped_train_val_cal_split(events_df, seed=seed)
    if precomputed_feats_t2 is not None:
        feat_t2 = precomputed_feats_t2.copy()
        if include_mission_id and "mission_id" not in feat_t2.columns:
            feat_t2 = feat_t2.merge(events_df[["event_uid", "mission_id"]], on="event_uid", how="left")
    else:
        feat_t2 = build_event_features(
            cdms_df,
            cutoff_days=DEFAULT_CUTOFF_DAYS,
            include_physics=include_physics,
            include_mission_id=include_mission_id,
        )
    # Drop duplicate metadata columns from feat_t2 if precomputed_feats_t2 already merged split_events
    drop_dup = [c for c in split_events.columns if c != "event_uid" and c in feat_t2.columns]
    if drop_dup:
        feat_t2 = feat_t2.drop(columns=drop_dup)
    merged = split_events.merge(feat_t2, on="event_uid", how="inner")
    if include_mission_id and "mission_id" not in merged.columns:
        merged["mission_id"] = split_events.set_index("event_uid").loc[merged["event_uid"], "mission_id"].values

    feature_cols = get_feature_columns(
        include_physics=include_physics,
        include_mission_id=include_mission_id,
        exclude_families=exclude_families,
    )

    df_fit = merged[merged["subset"] == "train_fit"].reset_index(drop=True)
    df_val = merged[merged["subset"] == "val"].reset_index(drop=True)
    df_cal = merged[merged["subset"] == "cal"].reset_index(drop=True)
    df_test = merged[merged["subset"] == "test"].reset_index(drop=True)

    # Optional multi-cutoff training augmentation strictly on train_fit events!
    if augment_cutoffs is not None and len(augment_cutoffs) > 1:
        fit_uids = set(df_fit["event_uid"])
        cdm_fit = cdms_df[cdms_df["event_uid"].isin(fit_uids)]
        aug_feats = build_multi_cutoff_features(
            cdm_fit,
            cutoffs=augment_cutoffs,
            include_physics=include_physics,
            include_mission_id=include_mission_id,
        )
        df_fit_train = split_events[["event_uid", "final_risk", "dangerous"]].merge(
            aug_feats, on="event_uid", how="inner"
        )
    else:
        df_fit_train = df_fit

    clf, reg, spread_reg = _fit_lgb_pair(
        df_fit_train[feature_cols],
        df_fit_train["dangerous"].to_numpy(dtype=int),
        df_fit_train["final_risk"].to_numpy(dtype=float),
        df_val[feature_cols],
        df_val["dangerous"].to_numpy(dtype=int),
        df_val["final_risk"].to_numpy(dtype=float),
        use_class_weight=use_class_weight,
        seed=seed,
    )

    # Baseline fitted on train_fit
    baseline = BaselineModel().fit(
        df_fit[feature_cols],
        df_fit["final_risk"].to_numpy(dtype=float),
        df_fit["dangerous"].to_numpy(dtype=int),
    )

    # Calibration & Conformal on held-out `cal` set
    raw_cal_probs = clf.predict_proba(df_cal[feature_cols])[:, 1]
    y_cal_bin = df_cal["dangerous"].to_numpy(dtype=int)
    calibrator = fit_calibrator(raw_cal_probs, y_cal_bin, method="auto")
    cal_probs = calibrator.predict_proba(raw_cal_probs)

    y_cal_risk = df_cal["final_risk"].to_numpy(dtype=float)
    y_hat_cal = reg.predict(df_cal[feature_cols])
    spread_cal = np.maximum(spread_reg.predict(df_cal[feature_cols]), 0.25)
    conformal_int = fit_split_conformal(
        y_cal_risk, y_hat_cal, spread_cal=spread_cal, alpha=alpha_conformal, spread_floor=0.25
    )

    crc = fit_conformal_risk_control(cal_probs, y_cal_bin, alpha_fnr=alpha_fnr, delta=0.05)

    # Default operating cost ratio chosen on `val` so recall matches or beats baseline recall
    raw_val_probs = clf.predict_proba(df_val[feature_cols])[:, 1]
    cal_val_probs = calibrator.predict_proba(raw_val_probs)
    base_val = baseline.predict(df_val[feature_cols])
    base_val_tp = int(np.sum((base_val["baseline_a_bin"] == 1) & (df_val["dangerous"] == 1)))
    base_val_recall = base_val_tp / max(int(df_val["dangerous"].sum()), 1)

    # Pick largest cost_ratio on val achieving >= base_val_recall (or >= 0.80)
    pos_val_probs = np.sort(cal_val_probs[df_val["dangerous"] == 1])
    if len(pos_val_probs) > 0:
        idx_target = max(0, int(np.floor((1.0 - max(base_val_recall, 0.75)) * len(pos_val_probs))))
        default_ratio = float(np.clip(pos_val_probs[idx_target] * 0.95, 0.01, 0.15))
    else:
        default_ratio = 0.05

    bundle = AegisModelBundle(
        model_version=MODEL_VERSION,
        feature_cols=feature_cols,
        clf=clf,
        reg=reg,
        spread_reg=spread_reg,
        calibrator=calibrator,
        conformal_interval=conformal_int,
        crc_result=crc,
        baseline=baseline,
        use_class_weight=use_class_weight,
        include_physics=include_physics,
        include_mission_id=include_mission_id,
        augmented=augment_cutoffs is not None and len(augment_cutoffs) > 1,
        default_cost_ratio=default_ratio,
    )

    preds: dict[str, pd.DataFrame] = {}
    for name, sub_df in [("val", df_val), ("cal", df_cal), ("test", df_test)]:
        raw_p = clf.predict_proba(sub_df[feature_cols])[:, 1]
        cal_p = calibrator.predict_proba(raw_p)
        pred_r = np.clip(reg.predict(sub_df[feature_cols]), -30.0, 0.0)
        spr = np.maximum(spread_reg.predict(sub_df[feature_cols]), 0.25)
        lo, hi = conformal_int.predict_interval(pred_r, spr)
        base_out = baseline.predict(sub_df[feature_cols])

        out_df = sub_df[[
            "event_uid", "event_id", "split", "mission_id", "c_object_type",
            "final_risk", "final_time_to_tca", "dangerous", "n_cdms_ge_2d",
        ]].copy()
        out_df["raw_prob"] = raw_p
        out_df["calibrated_prob"] = cal_p
        out_df["pred_final_risk"] = pred_r
        out_df["pred_spread"] = spr
        out_df["interval_lo"] = lo
        out_df["interval_hi"] = hi
        for k, v in base_out.items():
            out_df[k] = v
        preds[name] = out_df

    summary = {
        "model_version": MODEL_VERSION,
        "n_features": len(feature_cols),
        "counts": {
            "train_fit": int(len(df_fit)),
            "val": int(len(df_val)),
            "cal": int(len(df_cal)),
            "test": int(len(df_test)),
            "pos_train_fit": int(df_fit["dangerous"].sum()),
            "pos_val": int(df_val["dangerous"].sum()),
            "pos_cal": int(df_cal["dangerous"].sum()),
            "pos_test": int(df_test["dangerous"].sum()),
        },
        "default_cost_ratio": default_ratio,
        "calibration_val": calibration_summary(
            preds["val"]["raw_prob"].to_numpy(),
            preds["val"]["calibrated_prob"].to_numpy(),
            preds["val"]["dangerous"].to_numpy(),
        ),
        "calibration_test": calibration_summary(
            preds["test"]["raw_prob"].to_numpy(),
            preds["test"]["calibrated_prob"].to_numpy(),
            preds["test"]["dangerous"].to_numpy(),
        ),
        "conformal_test": evaluate_interval_coverage(
            preds["test"]["final_risk"].to_numpy(),
            preds["test"]["interval_lo"].to_numpy(),
            preds["test"]["interval_hi"].to_numpy(),
            preds["test"]["dangerous"].to_numpy() == 1,
        ),
        "conformal_q_hat": conformal_int.q_hat,
        "crc_statement": crc.statement,
        "crc_lambda": crc.lambda_threshold,
    }
    return bundle, preds, summary


def run_and_save_training(
    interim_dir: Path = INTERIM_DIR,
    processed_dir: Path = PROCESSED_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Load interim Parquet, extract features, train models, and persist artifacts."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    cdms = pd.read_parquet(interim_dir / "cdm.parquet")
    events = pd.read_parquet(interim_dir / "events.parquet")

    # Save full T-2d feature table for fast dashboard/API/MCP serving
    split_events = make_grouped_train_val_cal_split(events, seed=42)
    feats_t2 = build_event_features(cdms, cutoff_days=DEFAULT_CUTOFF_DAYS, include_physics=True, include_mission_id=False)
    feats_full = split_events.merge(feats_t2, on="event_uid", how="inner")
    feats_full.to_parquet(processed_dir / "features_t2.parquet", index=False)

    bundle, preds, summary = train_aegis_pipeline(
        cdms,
        events,
        include_physics=True,
        include_mission_id=False,
        use_class_weight=False,
        precomputed_feats_t2=feats_t2,
    )

    joblib.dump(bundle, results_dir / "aegis_bundle.joblib")
    for name, df_p in preds.items():
        df_p.to_parquet(results_dir / f"predictions_{name}.parquet", index=False)
    (results_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_and_save_training()
    print(json.dumps(res, indent=2))
