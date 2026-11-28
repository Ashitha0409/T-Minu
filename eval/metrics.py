"""Section 11 & Standout Evaluation Harness: bootstrap CIs, equal-recall, LOMO, value-of-waiting, failure gallery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, mean_squared_error, roc_auc_score

from aegis.calibrate import expected_calibration_error
from aegis.conformal import evaluate_interval_coverage
from aegis.decide import expected_cost_curve
from aegis.features import build_event_features, get_feature_columns
from aegis.ingest import DANGEROUS_THRESHOLD, INTERIM_DIR, RESULTS_DIR
from aegis.models import AegisModelBundle, BaselineModel, _fit_lgb_pair
from aegis.splits import iter_lomo_splits


def f_beta_score(y_true: np.ndarray, y_pred: np.ndarray, beta: float = 2.0) -> float:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    if tp == 0:
        return 0.0
    b2 = beta * beta
    denom = (1.0 + b2) * tp + b2 * fn + fp
    return float((1.0 + b2) * tp / max(denom, 1e-12))


def find_threshold_at_target_recall(
    y_true: np.ndarray,
    scores: np.ndarray,
    target_recall: float,
) -> tuple[float, dict[str, Any]]:
    """Find highest score threshold that achieves at least `target_recall` on dangerous events."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos_scores = np.sort(s[y == 1])
    if len(pos_scores) == 0:
        return 0.5, {"recall": 0.0, "missed": 0, "manoeuvres": 0, "unnecessary_manoeuvres": 0}

    # Want recall >= target_recall -> at most floor((1 - target_recall) * n_pos) misses
    n_pos = len(pos_scores)
    max_misses = int(np.floor((1.0 - target_recall + 1e-12) * n_pos))
    max_misses = max(0, min(max_misses, n_pos - 1))
    thresh = float(pos_scores[max_misses])
    pred = (s >= thresh).astype(int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    return thresh, {
        "threshold": thresh,
        "recall": float(tp / n_pos),
        "missed_dangerous": fn,
        "manoeuvres": tp + fp,
        "unnecessary_manoeuvres": fp,
        "f2": f_beta_score(y, pred, beta=2.0),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    values_fn: Any,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Resample events with replacement to compute 95% bootstrap CIs for a dict of scalar metrics."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = values_fn(np.arange(n))
    samples: dict[str, list[float]] = {k: [] for k in point}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        # Ensure at least 1 positive in bootstrap sample for rank metrics
        if y_true[idx].sum() == 0:
            continue
        m = values_fn(idx)
        for k, v in m.items():
            if np.isfinite(v):
                samples[k].append(float(v))

    out: dict[str, dict[str, float]] = {}
    for k, pt in point.items():
        arr = np.asarray(samples[k], dtype=float)
        if len(arr) >= 20:
            out[k] = {
                "point": round(float(pt), 6),
                "ci_low": round(float(np.quantile(arr, 0.025)), 6),
                "ci_high": round(float(np.quantile(arr, 0.975)), 6),
            }
        else:
            out[k] = {"point": round(float(pt), 6), "ci_low": float("nan"), "ci_high": float("nan")}
    return out


def compute_scoreboard(
    pred_df: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute full AEGIS vs Baseline A/B scoreboard with 95% event-bootstrap CIs."""
    y = pred_df["dangerous"].to_numpy(dtype=int)
    y_risk = pred_df["final_risk"].to_numpy(dtype=float)

    base_bin = pred_df["baseline_a_bin"].to_numpy(dtype=int)
    base_risk = pred_df["baseline_a_risk"].to_numpy(dtype=float)
    base_prob = pred_df["baseline_a_prob"].to_numpy(dtype=float)

    aegis_prob = pred_df["calibrated_prob"].to_numpy(dtype=float)
    aegis_risk = pred_df["pred_final_risk"].to_numpy(dtype=float)

    base_recall_pt = float(np.sum((y == 1) & (base_bin == 1)) / max(int(y.sum()), 1))
    eq_thresh, _ = find_threshold_at_target_recall(y, aegis_prob, target_recall=base_recall_pt)

    def _eval_idx(idx: np.ndarray) -> dict[str, float]:
        yi = y[idx]
        yri = y_risk[idx]
        bbi = base_bin[idx]
        bri = base_risk[idx]
        bpi = base_prob[idx]
        api = aegis_prob[idx]
        ari = aegis_risk[idx]

        # Baseline A metrics
        b_tp = int(np.sum((yi == 1) & (bbi == 1)))
        b_fp = int(np.sum((yi == 0) & (bbi == 1)))
        b_fn = int(np.sum((yi == 1) & (bbi == 0)))
        b_rec = b_tp / max(int(yi.sum()), 1)

        # AEGIS at fixed equal-recall threshold (and dynamic equal-recall per sample for comparison)
        abi = (api >= eq_thresh).astype(int)
        a_tp = int(np.sum((yi == 1) & (abi == 1)))
        a_fp = int(np.sum((yi == 0) & (abi == 1)))
        a_fn = int(np.sum((yi == 1) & (abi == 0)))

        ece_a, _ = expected_calibration_error(api, yi)
        ece_b, _ = expected_calibration_error(bpi, yi)

        dang_m = yi == 1
        return {
            "baseline_recall": b_rec,
            "baseline_missed": float(b_fn),
            "baseline_unnecessary_manoeuvres": float(b_fp),
            "baseline_workload_flagged": float(b_tp + b_fp),
            "baseline_f2": f_beta_score(yi, bbi, beta=2.0),
            "baseline_pr_auc": float(average_precision_score(yi, bpi)),
            "baseline_roc_auc": float(roc_auc_score(yi, bpi)),
            "baseline_brier": float(brier_score_loss(yi, bpi)),
            "baseline_ece": ece_b,
            "baseline_mse_all": float(mean_squared_error(yri, bri)),
            "baseline_mse_dangerous": float(mean_squared_error(yri[dang_m], bri[dang_m])),
            "aegis_eq_recall": float(a_tp / max(int(yi.sum()), 1)),
            "aegis_eq_missed": float(a_fn),
            "aegis_eq_unnecessary_manoeuvres": float(a_fp),
            "aegis_eq_workload_flagged": float(a_tp + a_fp),
            "aegis_eq_f2": f_beta_score(yi, abi, beta=2.0),
            "aegis_pr_auc": float(average_precision_score(yi, api)),
            "aegis_roc_auc": float(roc_auc_score(yi, api)),
            "aegis_brier": float(brier_score_loss(yi, api)),
            "aegis_ece": ece_a,
            "aegis_mse_all": float(mean_squared_error(yri, ari)),
            "aegis_mse_dangerous": float(mean_squared_error(yri[dang_m], ari[dang_m])),
            "unnecessary_reduction_pct": float(100.0 * (b_fp - a_fp) / max(b_fp, 1)),
        }

    cis = bootstrap_ci(y, _eval_idx, n_boot=n_boot, seed=seed)
    cov = evaluate_interval_coverage(
        y_risk,
        pred_df["interval_lo"].to_numpy(),
        pred_df["interval_hi"].to_numpy(),
        dangerous_mask=(y == 1),
    )

    cost_aegis = expected_cost_curve(y, aegis_prob)
    cost_base = expected_cost_curve(y, base_prob)

    return {
        "n_events": int(len(pred_df)),
        "n_positives": int(y.sum()),
        "equal_recall_threshold": eq_thresh,
        "metrics_with_95ci": cis,
        "conformal_coverage": cov,
        "cost_curve_aegis": cost_aegis.to_dict(orient="records"),
        "cost_curve_baseline": cost_base.to_dict(orient="records"),
    }


def run_lomo_evaluation(
    cdms_df: pd.DataFrame,
    events_df: pd.DataFrame,
    include_physics: bool = True,
    seed: int = 42,
    precomputed_feats_t2: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Standout #5: Leave-One-Mission-Out cross-mission evaluation (all eligible events)."""
    if precomputed_feats_t2 is not None:
        feats_t2 = precomputed_feats_t2.copy()
        drop_dup = [c for c in events_df.columns if c != "event_uid" and c in feats_t2.columns]
        if drop_dup:
            feats_t2 = feats_t2.drop(columns=drop_dup)
    else:
        feats_t2 = build_event_features(
            cdms_df, cutoff_days=2.0, include_physics=include_physics, include_mission_id=False
        )
    elig = events_df[events_df["eligible"]].merge(feats_t2, on="event_uid", how="inner")
    feature_cols = get_feature_columns(include_physics=include_physics, include_mission_id=False)

    splits = iter_lomo_splits(elig, min_events_in_mission=40, min_positives_in_mission=2)
    per_mission: list[dict[str, Any]] = []

    for mid, tr_uids, te_uids in splits:
        tr_df = elig[elig["event_uid"].isin(set(tr_uids))].reset_index(drop=True)
        te_df = elig[elig["event_uid"].isin(set(te_uids))].reset_index(drop=True)

        # Quick inner val (20% of tr_df) for early stopping
        val_mask = np.arange(len(tr_df)) % 5 == 0
        clf, reg, _ = _fit_lgb_pair(
            tr_df.loc[~val_mask, feature_cols],
            tr_df.loc[~val_mask, "dangerous"].to_numpy(int),
            tr_df.loc[~val_mask, "final_risk"].to_numpy(float),
            tr_df.loc[val_mask, feature_cols],
            tr_df.loc[val_mask, "dangerous"].to_numpy(int),
            tr_df.loc[val_mask, "final_risk"].to_numpy(float),
            use_class_weight=False,
            seed=seed,
        )
        base = BaselineModel().fit(
            tr_df[feature_cols],
            tr_df["final_risk"].to_numpy(float),
            tr_df["dangerous"].to_numpy(int),
        )
        b_out = base.predict(te_df[feature_cols])

        y_te = te_df["dangerous"].to_numpy(int)
        yr_te = te_df["final_risk"].to_numpy(float)
        p_aegis = clf.predict_proba(te_df[feature_cols])[:, 1]
        r_aegis = np.clip(reg.predict(te_df[feature_cols]), -30.0, 0.0)

        per_mission.append({
            "mission_id": mid,
            "n_events": int(len(te_df)),
            "n_positives": int(y_te.sum()),
            "aegis_pr_auc": round(float(average_precision_score(y_te, p_aegis)), 4),
            "baseline_pr_auc": round(float(average_precision_score(y_te, b_out["baseline_a_prob"])), 4),
            "aegis_mse": round(float(mean_squared_error(yr_te, r_aegis)), 4),
            "baseline_mse": round(float(mean_squared_error(yr_te, b_out["baseline_a_risk"])), 4),
        })

    df_m = pd.DataFrame(per_mission)
    return {
        "n_missions_evaluated": int(len(df_m)),
        "mean_aegis_pr_auc": round(float(df_m["aegis_pr_auc"].mean()), 4) if len(df_m) else 0.0,
        "mean_baseline_pr_auc": round(float(df_m["baseline_pr_auc"].mean()), 4) if len(df_m) else 0.0,
        "mean_aegis_mse": round(float(df_m["aegis_mse"].mean()), 4) if len(df_m) else 0.0,
        "mean_baseline_mse": round(float(df_m["baseline_mse"].mean()), 4) if len(df_m) else 0.0,
        "per_mission": per_mission,
    }


def compute_value_of_waiting_curve(
    cdms_df: pd.DataFrame,
    events_df: pd.DataFrame,
    bundle: AegisModelBundle,
    cutoffs: tuple[float, ...] = (6.0, 5.0, 4.0, 3.0, 2.0),
    cost_ratio: float = 0.05,
) -> list[dict[str, Any]]:
    """Step 7.4: Evaluate decision quality vs lead time on eligible test events.

    Note: `test_data.csv` only contains CDMs >= 2.0 days before TCA, so cutoffs stop at 2.0d.
    """
    test_events = events_df[(events_df["split"] == "test") & (events_df["eligible"])].copy()
    test_cdms = cdms_df[cdms_df["event_uid"].isin(set(test_events["event_uid"]))].copy()

    curve: list[dict[str, Any]] = []
    for c in cutoffs:
        feats = build_event_features(
            test_cdms,
            cutoff_days=float(c),
            include_physics=bundle.include_physics,
            include_mission_id=bundle.include_mission_id,
        )
        merged = test_events.merge(feats, on="event_uid", how="inner")
        if merged.empty or merged["dangerous"].sum() == 0:
            continue

        y = merged["dangerous"].to_numpy(int)
        p_aegis = bundle.calibrator.predict_proba(bundle.clf.predict_proba(merged[bundle.feature_cols])[:, 1])
        b_out = bundle.baseline.predict(merged[bundle.feature_cols])
        p_base = b_out["baseline_a_prob"]
        b_bin = b_out["baseline_a_bin"]

        # Expected cost at fixed cost_ratio
        a_pred = (p_aegis >= cost_ratio).astype(int)
        a_fp = int(np.sum((y == 0) & (a_pred == 1)))
        a_fn = int(np.sum((y == 1) & (a_pred == 0)))
        a_tp = int(np.sum((y == 1) & (a_pred == 1)))

        b_fp = int(np.sum((y == 0) & (b_bin == 1)))
        b_fn = int(np.sum((y == 1) & (b_bin == 0)))
        b_tp = int(np.sum((y == 1) & (b_bin == 1)))

        n = len(y)
        curve.append({
            "cutoff_days": float(c),
            "analysis_only": bool(c < 2.0),
            "n_events": int(n),
            "n_positives": int(y.sum()),
            "aegis_pr_auc": round(float(average_precision_score(y, p_aegis)), 4),
            "baseline_pr_auc": round(float(average_precision_score(y, p_base)), 4),
            "aegis_expected_cost": round(float((cost_ratio * (a_tp + a_fp) + a_fn) / n), 5),
            "baseline_expected_cost": round(float((cost_ratio * (b_tp + b_fp) + b_fn) / n), 5),
            "aegis_recall": round(float(a_tp / max(y.sum(), 1)), 4),
            "baseline_recall": round(float(b_tp / max(y.sum(), 1)), 4),
            "aegis_unnecessary": a_fp,
            "baseline_unnecessary": b_fp,
        })
    return curve


def build_failure_gallery(
    pred_df: pd.DataFrame,
    feats_df: pd.DataFrame,
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """Collect 5-10 informative failure cases (false negatives & false positives) with honest reasons."""
    merged = pred_df.merge(
        feats_df[[
            "event_uid", "last_risk", "max_risk", "risk_slope_all",
            "dilution_gap_last", "comb_pos_sigma_last", "comb_pos_sigma_ratio",
        ]],
        on="event_uid",
        how="left",
    )
    merged["abs_err"] = np.abs(merged["final_risk"] - merged["pred_final_risk"])

    gallery: list[dict[str, Any]] = []
    # Missed dangerous events (dangerous=1, low calibrated_prob)
    fns = merged[merged["dangerous"] == 1].sort_values("calibrated_prob", ascending=True).head(top_n // 2)
    for _, r in fns.iterrows():
        if float(r["last_risk"]) <= -10.0:
            reason = "Late risk spike after T-2d: pre-cutoff history stayed deeply low (no early signal)."
        elif float(r.get("dilution_gap_last", 0.0) or 0.0) >= 1.5:
            reason = "Probability dilution: large covariance suppressed reported risk before T-2d."
        else:
            reason = "Borderline trajectory decayed slightly before T-2d then re-intensified near TCA."
        gallery.append({
            "event_uid": str(r["event_uid"]),
            "failure_type": "False Negative / Underestimated Risk",
            "final_risk": round(float(r["final_risk"]), 3),
            "pred_final_risk": round(float(r["pred_final_risk"]), 3),
            "last_risk_t2": round(float(r["last_risk"]), 3),
            "calibrated_prob": round(float(r["calibrated_prob"]), 4),
            "baseline_a_bin": int(r["baseline_a_bin"]),
            "reason": reason,
        })

    # High-confidence false alarms (dangerous=0, high calibrated_prob)
    fps = merged[merged["dangerous"] == 0].sort_values("calibrated_prob", ascending=False).head(top_n - len(gallery))
    for _, r in fps.iterrows():
        if float(r["final_risk"]) <= -29.9:
            reason = "Late tracking refinement collapsed miss geometry to -30 floor after T-2d."
        else:
            reason = "Sustained high pre-cutoff risk (< -6) that partially decayed only inside T-2d."
        gallery.append({
            "event_uid": str(r["event_uid"]),
            "failure_type": "False Positive / Late Decay",
            "final_risk": round(float(r["final_risk"]), 3),
            "pred_final_risk": round(float(r["pred_final_risk"]), 3),
            "last_risk_t2": round(float(r["last_risk"]), 3),
            "calibrated_prob": round(float(r["calibrated_prob"]), 4),
            "baseline_a_bin": int(r["baseline_a_bin"]),
            "reason": reason,
        })
    return gallery


def run_full_evaluation(
    interim_dir: Path = INTERIM_DIR,
    processed_dir: Path = Path("data/processed"),
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Run and persist scoreboard, LOMO, value-of-waiting, and failure gallery."""
    cdms = pd.read_parquet(interim_dir / "cdm.parquet")
    events = pd.read_parquet(interim_dir / "events.parquet")
    feats = pd.read_parquet(processed_dir / "features_t2.parquet")
    pred_test = pd.read_parquet(results_dir / "predictions_test.parquet")
    bundle: AegisModelBundle = joblib.load(results_dir / "aegis_bundle.joblib")

    scoreboard = compute_scoreboard(pred_test, n_boot=1000, seed=42)
    lomo = run_lomo_evaluation(cdms, events, include_physics=bundle.include_physics, precomputed_feats_t2=feats)
    vow = compute_value_of_waiting_curve(cdms, events, bundle, cost_ratio=bundle.default_cost_ratio)
    gallery = build_failure_gallery(pred_test, feats, top_n=8)

    full = {
        "scoreboard_test": scoreboard,
        "lomo_evaluation": lomo,
        "value_of_waiting": vow,
        "failure_gallery": gallery,
    }
    (results_dir / "eval_results.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    return full


if __name__ == "__main__":
    out = run_full_evaluation()
    print(json.dumps(out["scoreboard_test"]["metrics_with_95ci"], indent=2))
    print("LOMO:", json.dumps({k: v for k, v in out["lomo_evaluation"].items() if k != "per_mission"}, indent=2))
