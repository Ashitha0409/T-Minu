"""Shared read-only tool backend used by FastAPI, MCP server, Copilot, and Dashboard."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from aegis.decide import DecisionConfig, decide_events, expected_cost_curve, optimal_stopping_policy_step
from aegis.explain import EventExplainer
from aegis.features import build_event_features
from aegis.ingest import DANGEROUS_THRESHOLD, INTERIM_DIR, RESULTS_DIR
from aegis.models import AegisModelBundle, PROCESSED_DIR
from aegis.physics import compute_cdm_physics
from aegis.triage import fit_alarm_archetypes, rank_fleet_queue


class AegisStore:
    """Lazy-loaded read-only data and model store."""

    def __init__(
        self,
        interim_dir: Path = INTERIM_DIR,
        processed_dir: Path = PROCESSED_DIR,
        results_dir: Path = RESULTS_DIR,
    ) -> None:
        self.cdms = pd.read_parquet(interim_dir / "cdm.parquet")
        self.events = pd.read_parquet(interim_dir / "events.parquet")
        self.features_t2 = pd.read_parquet(processed_dir / "features_t2.parquet")
        self.pred_test = pd.read_parquet(results_dir / "predictions_test.parquet")
        self.bundle: AegisModelBundle = joblib.load(results_dir / "aegis_bundle.joblib")
        self.explainer = EventExplainer(
            self.bundle.clf,
            self.bundle.reg,
            self.bundle.feature_cols,
            self.bundle.model_version,
        )
        self._feat_by_uid = self.features_t2.set_index("event_uid", drop=False)
        self._ev_by_uid = self.events.set_index("event_uid", drop=False)

        # Precompute test merged view + archetypes + ops-room timeline features once
        test_feats = self.features_t2[self.features_t2["subset"] == "test"].copy()
        drop_cols = [
            c for c in [
                "event_id", "split", "mission_id", "c_object_type",
                "final_risk", "final_time_to_tca", "dangerous", "n_cdms_ge_2d",
            ]
            if c in test_feats.columns
        ]
        self.test_merged = self.pred_test.merge(
            test_feats.drop(columns=drop_cols),
            on="event_uid",
            how="inner",
        )
        self.archetypes_df, self.archetypes_meta = fit_alarm_archetypes(
            test_feats, events_df=self.events, n_clusters=4, seed=42
        )
        self.test_merged = self.test_merged.merge(
            self.archetypes_df[["event_uid", "archetype"]], on="event_uid", how="left"
        )
        self._ops_cache: dict[float, pd.DataFrame] = {}

    def resolve_uid(self, event_id: str | int) -> str:
        s = str(event_id).strip()
        if s in self._ev_by_uid.index:
            return s
        for prefix in ("test_", "train_"):
            cand = f"{prefix}{s}"
            if cand in self._ev_by_uid.index:
                return cand
        raise KeyError(f"Unknown event_id '{event_id}'")

    def get_ops_sim_frame(self, cutoff_days: float) -> pd.DataFrame:
        key = round(float(cutoff_days), 1)
        if key not in self._ops_cache:
            pos_uids = self.test_merged[self.test_merged["dangerous"] == 1]["event_uid"].tolist()
            neg_uids = self.test_merged[self.test_merged["dangerous"] == 0]["event_uid"].head(200).tolist()
            sim_uids = pos_uids + neg_uids
            sim_cdms = self.cdms[
                (self.cdms["event_uid"].isin(sim_uids)) & (~self.cdms["is_private_target"])
            ].copy()
            feats = build_event_features(
                sim_cdms,
                cutoff_days=key,
                include_physics=self.bundle.include_physics,
                include_mission_id=self.bundle.include_mission_id,
            )
            ev = self.test_merged[["event_uid", "dangerous", "final_risk"]].merge(
                feats, on="event_uid", how="inner"
            )
            if not ev.empty:
                X = ev[self.bundle.feature_cols]
                ev["cal_prob"] = self.bundle.calibrator.predict_proba(
                    self.bundle.clf.predict_proba(X)[:, 1]
                )
                ev["pred_risk"] = np.clip(self.bundle.reg.predict(X), -30.0, 0.0)
                spr = np.maximum(self.bundle.spread_reg.predict(X), 0.25)
                lo, hi = self.bundle.conformal_interval.predict_interval(
                    ev["pred_risk"].to_numpy(), spr
                )
                ev["interval_lo"] = lo
                ev["interval_hi"] = hi
            self._ops_cache[key] = ev
        return self._ops_cache[key]


@lru_cache(maxsize=1)
def get_store() -> AegisStore:
    return AegisStore()


def tool_get_event(event_id: str | int, include_future_truth: bool = False) -> dict[str, Any]:
    """MCP Tool 1: Metadata, CDM history (<= cutoff unless truth explicitly requested), key sigmas."""
    store = get_store()
    uid = store.resolve_uid(event_id)
    ev = store._ev_by_uid.loc[uid]
    cdms = store.cdms[store.cdms["event_uid"] == uid].sort_values("time_to_tca", ascending=False)
    if not include_future_truth:
        cdms = cdms[(cdms["time_to_tca"] >= 2.0) & (~cdms["is_private_target"])]

    history = []
    for _, r in cdms.iterrows():
        history.append({
            "cdm_index": int(r["cdm_index"]),
            "time_to_tca": round(float(r["time_to_tca"]), 4),
            "risk": round(float(r["risk"]), 4),
            "max_risk_estimate": round(float(r["max_risk_estimate"]), 4) if np.isfinite(r["max_risk_estimate"]) else None,
            "miss_distance_m": round(float(r["miss_distance"]), 2),
            "t_sigma_r_m": round(float(r["t_sigma_r"]), 2),
            "t_sigma_t_m": round(float(r["t_sigma_t"]), 2),
            "c_sigma_r_m": round(float(r["c_sigma_r"]), 2) if np.isfinite(r["c_sigma_r"]) else None,
            "c_sigma_t_m": round(float(r["c_sigma_t"]), 2) if np.isfinite(r["c_sigma_t"]) else None,
        })

    out: dict[str, Any] = {
        "source": "aegis.tools_core.get_event",
        "model_version": store.bundle.model_version,
        "event_uid": uid,
        "split": str(ev["split"]),
        "mission_id": int(ev["mission_id"]),
        "c_object_type": str(ev["c_object_type"]),
        "n_cdms_visible": len(history),
        "cdm_history": history,
    }
    if include_future_truth:
        out["final_risk"] = round(float(ev["final_risk"]), 4)
        out["final_time_to_tca"] = round(float(ev["final_time_to_tca"]), 4)
        out["dangerous"] = bool(int(ev["dangerous"]) == 1)
    return out


def tool_recommend_action(
    event_id: str | int,
    cost_ratio: float | None = None,
    lead_time_days: float = 2.0,
) -> dict[str, Any]:
    """MCP Tool 2: Action, calibrated probability, forecast final risk, conformal interval, what-if."""
    store = get_store()
    uid = store.resolve_uid(event_id)
    ratio = float(cost_ratio) if cost_ratio is not None else float(store.bundle.default_cost_ratio)
    lead = float(lead_time_days)

    if abs(lead - 2.0) < 1e-6 and uid in store._feat_by_uid.index:
        feat_row = store._feat_by_uid.loc[[uid]].copy()
    else:
        ev_cdms = store.cdms[store.cdms["event_uid"] == uid]
        feat_row = build_event_features(
            ev_cdms,
            cutoff_days=lead,
            include_physics=store.bundle.include_physics,
            include_mission_id=store.bundle.include_mission_id,
        )
        if feat_row.empty:
            return {
                "source": "aegis.tools_core.recommend_action",
                "model_version": store.bundle.model_version,
                "event_uid": uid,
                "error": f"No CDMs available at lead_time_days >= {lead}",
            }

    X = feat_row[store.bundle.feature_cols]
    raw_p = float(store.bundle.clf.predict_proba(X)[:, 1][0])
    cal_p = float(store.bundle.calibrator.predict_proba(np.array([raw_p]))[0])
    pred_r = float(np.clip(store.bundle.reg.predict(X)[0], -30.0, 0.0))
    spr = float(max(store.bundle.spread_reg.predict(X)[0], 0.25))
    lo, hi = store.bundle.conformal_interval.predict_interval(np.array([pred_r]), np.array([spr]))

    cfg = DecisionConfig(
        cost_ratio=ratio,
        crc_prob_floor=store.bundle.crc_result.lambda_threshold,
    )
    dec = decide_events(
        feat_row,
        cal_probs=np.array([cal_p]),
        pred_final_risk=np.array([pred_r]),
        interval_lo=lo,
        interval_hi=hi,
        config=cfg,
    ).iloc[0]

    stop_step = optimal_stopping_policy_step(
        calibrated_prob=cal_p,
        interval_lo=float(lo[0]),
        interval_hi=float(hi[0]),
        time_to_tca=float(feat_row["last_time_to_tca"].iloc[0]),
        comb_pos_sigma_rate_per_day=float(feat_row["comb_pos_sigma_rate_per_day"].iloc[0]),
        dilution_flagged=bool(dec["dilution_flagged"]),
        cost_ratio=ratio,
    )

    return {
        "source": "aegis.tools_core.recommend_action",
        "model_version": store.bundle.model_version,
        "event_uid": uid,
        "cost_ratio": round(ratio, 5),
        "lead_time_days": round(lead, 3),
        "action": str(dec["action"]),
        "optimal_stopping_action": str(stop_step["policy_action"]),
        "calibrated_prob": round(cal_p, 5),
        "forecast_final_risk": round(pred_r, 4),
        "conformal_interval": [round(float(lo[0]), 4), round(float(hi[0]), 4)],
        "coverage_level": round(1.0 - store.bundle.conformal_interval.alpha, 3),
        "risk_threshold": cfg.risk_threshold,
        "confidence": str(dec["confidence"]),
        "dilution_flagged": bool(dec["dilution_flagged"]),
        "tracking_recommended": bool(dec["tracking_recommended"]),
        "crc_lambda_threshold": round(store.bundle.crc_result.lambda_threshold, 5),
        "reason": str(dec["reason"]),
        "note": "Advisory recommendation only; human operator confirms before execution.",
    }


def tool_explain_event(event_id: str | int, top_k: int = 6) -> dict[str, Any]:
    """MCP Tool 3: Top SHAP feature attributions in plain English names."""
    store = get_store()
    uid = store.resolve_uid(event_id)
    feat_row = store._feat_by_uid.loc[[uid]]
    exp = store.explainer.explain_row(feat_row, top_k=top_k)
    exp["source"] = "aegis.tools_core.explain_event"
    exp["event_uid"] = uid
    return exp


def tool_recompute_pc(event_id: str | int, cdm_index: int = -1) -> dict[str, Any]:
    """MCP Tool 4: Physics Pc and encounter-plane geometry for a visible pre-cutoff CDM."""
    store = get_store()
    uid = store.resolve_uid(event_id)
    cdms = store.cdms[
        (store.cdms["event_uid"] == uid)
        & (store.cdms["time_to_tca"] >= 2.0)
        & (~store.cdms["is_private_target"])
    ].sort_values("time_to_tca", ascending=False)
    if cdms.empty:
        return {
            "source": "aegis.tools_core.recompute_pc",
            "model_version": store.bundle.model_version,
            "event_uid": uid,
            "error": "No pre-cutoff CDMs available.",
        }

    if cdm_index < 0 or cdm_index >= len(cdms):
        row = cdms.iloc[-1]
    else:
        row = cdms.iloc[int(cdm_index)]

    res = compute_cdm_physics(row.to_dict())
    return {
        "source": "aegis.tools_core.recompute_pc",
        "model_version": store.bundle.model_version,
        "event_uid": uid,
        "cdm_index": int(row["cdm_index"]),
        "time_to_tca": round(float(row["time_to_tca"]), 4),
        "reported_risk": round(float(row["risk"]), 4),
        "physics_pc": float(f"{res.pc:.4e}") if np.isfinite(res.pc) else None,
        "physics_log10_pc": round(res.log10_pc, 4) if np.isfinite(res.log10_pc) else None,
        "hard_body_radius_m": round(res.hard_body_radius_m, 3),
        "miss_2d_m": [round(res.miss_2d_m[0], 2), round(res.miss_2d_m[1], 2)],
        "miss_plane_norm_m": round(res.miss_plane_norm_m, 2),
        "target_ellipse_1sigma": {k: round(v, 2) for k, v in res.target_ellipse.items()},
        "chaser_ellipse_1sigma": {k: round(v, 2) for k, v in res.chaser_ellipse.items()},
        "combined_ellipse_1sigma": {k: round(v, 2) for k, v in res.combined_ellipse.items()},
        "valid": res.valid,
        "approximation_note": res.approximation_note,
    }


def tool_rank_queue(
    budget: int = 20,
    analyst_budget: int = 40,
    cost_ratio: float | None = None,
) -> dict[str, Any]:
    """MCP Tool 5: Ranked fleet triage queue under finite manoeuvre & analyst budgets."""
    store = get_store()
    ratio = float(cost_ratio) if cost_ratio is not None else float(store.bundle.default_cost_ratio)
    test_feats = store.features_t2[store.features_t2["subset"] == "test"].reset_index(drop=True)
    test_preds = store.pred_test.set_index("event_uid").loc[test_feats["event_uid"]].reset_index()

    cfg = DecisionConfig(cost_ratio=ratio, crc_prob_floor=store.bundle.crc_result.lambda_threshold)
    dec = decide_events(
        test_feats,
        cal_probs=test_preds["calibrated_prob"].to_numpy(),
        pred_final_risk=test_preds["pred_final_risk"].to_numpy(),
        interval_lo=test_preds["interval_lo"].to_numpy(),
        interval_hi=test_preds["interval_hi"].to_numpy(),
        config=cfg,
    )
    triage = rank_fleet_queue(
        dec,
        manoeuvre_budget=int(budget),
        analyst_budget=int(analyst_budget),
        cost_ratio=ratio,
        baseline_probs=test_preds["baseline_a_prob"].to_numpy(),
    )
    top_n = triage["queue"].head(int(budget) + 10)
    items = []
    for _, r in top_n.iterrows():
        items.append({
            "priority_rank": int(r["priority_rank"]),
            "event_uid": str(r["event_uid"]),
            "action": str(r["action"]),
            "budget_allocation": str(r["budget_allocation"]),
            "calibrated_prob": round(float(r["calibrated_prob"]), 4),
            "forecast_final_risk": round(float(r["forecast_final_risk"]), 3),
            "expected_loss_avoided": round(float(r["expected_loss_avoided"]), 4),
        })

    return {
        "source": "aegis.tools_core.rank_queue",
        "model_version": store.bundle.model_version,
        "manoeuvre_budget": int(budget),
        "analyst_budget": int(analyst_budget),
        "cost_ratio": round(ratio, 5),
        "manoeuvre_slots_used": triage["manoeuvre_slots_used"],
        "analyst_slots_used": triage["analyst_slots_used"],
        "expected_loss_avoided_aegis": round(triage["expected_loss_avoided_aegis"], 3),
        "expected_loss_avoided_baseline": round(triage["expected_loss_avoided_baseline"] or 0.0, 3),
        "top_ranked_events": items,
    }


def ui_overview(
    cost_ratio: float = 0.05,
    use_crc: bool = True,
    use_dilution: bool = True,
    enable_tracking: bool = True,
    manoeuvre_budget: int = 25,
    analyst_budget: int = 50,
    limit: int = 120,
) -> dict[str, Any]:
    """Full UI overview payload: KPIs, ranked queue, preset event IDs, cost curves."""
    store = get_store()
    tm = store.test_merged
    cfg = DecisionConfig(
        cost_ratio=float(cost_ratio),
        enable_tracking_action=enable_tracking,
        crc_prob_floor=store.bundle.crc_result.lambda_threshold if use_crc else None,
    )
    dec = decide_events(
        tm,
        cal_probs=tm["calibrated_prob"].to_numpy(),
        pred_final_risk=tm["pred_final_risk"].to_numpy(),
        interval_lo=tm["interval_lo"].to_numpy(),
        interval_hi=tm["interval_hi"].to_numpy(),
        config=cfg,
        use_conformal=True,
        use_dilution_guard=use_dilution,
    )
    triage = rank_fleet_queue(
        dec,
        manoeuvre_budget=int(manoeuvre_budget),
        analyst_budget=int(analyst_budget),
        cost_ratio=float(cost_ratio),
        baseline_probs=tm["baseline_a_prob"].to_numpy(),
    )
    q = triage["queue"].merge(
        tm[[
            "event_uid", "mission_id", "c_object_type", "last_risk",
            "last_time_to_tca", "comb_pos_sigma_last", "baseline_a_bin",
            "dangerous", "archetype", "n_cdms_ge_2d",
        ]],
        on="event_uid",
        how="left",
    )

    counts = dec["action"].value_counts().to_dict()
    # Presets for 1-click inspection
    base_missed = q[(q["baseline_a_bin"] == 0) & (q["dangerous"] == 1)]
    dil_cases = q[q["dilution_flagged"]]
    false_alarm = q[(q["baseline_a_bin"] == 1) & (q["dangerous"] == 0)]
    presets = {
        "baseline_missed": str(base_missed["event_uid"].iloc[0]) if not base_missed.empty else str(q["event_uid"].iloc[0]),
        "dilution_case": str(dil_cases["event_uid"].iloc[0]) if not dil_cases.empty else str(q["event_uid"].iloc[0]),
        "highest_risk": str(q["event_uid"].iloc[0]),
        "baseline_false_alarm": str(false_alarm["event_uid"].iloc[0]) if not false_alarm.empty else str(q["event_uid"].iloc[0]),
    }

    y_te = tm["dangerous"].to_numpy(int)
    cc_a = expected_cost_curve(y_te, tm["calibrated_prob"].to_numpy())
    cc_b = expected_cost_curve(y_te, tm["baseline_a_prob"].to_numpy())
    op_pred = (tm["calibrated_prob"].to_numpy() >= float(cost_ratio)).astype(int)
    op_cost = float((float(cost_ratio) * op_pred.sum() + np.sum((y_te == 1) & (op_pred == 0))) / len(y_te))

    queue_rows = []
    for _, r in q.head(limit).iterrows():
        queue_rows.append({
            "priority_rank": int(r["priority_rank"]),
            "event_uid": str(r["event_uid"]),
            "mission_id": int(r["mission_id"]),
            "c_object_type": str(r["c_object_type"]),
            "action": str(r["action"]),
            "budget_allocation": str(r["budget_allocation"]),
            "calibrated_prob": round(float(r["calibrated_prob"]), 4),
            "forecast_final_risk": round(float(r["forecast_final_risk"]), 2),
            "interval_lo": round(float(r["interval_lo"]), 2),
            "interval_hi": round(float(r["interval_hi"]), 2),
            "last_risk": round(float(r["last_risk"]), 2),
            "last_time_to_tca": round(float(r["last_time_to_tca"]), 2),
            "comb_pos_sigma_last": round(float(r["comb_pos_sigma_last"]), 1),
            "dilution_flagged": bool(r["dilution_flagged"]),
            "tracking_recommended": bool(r["tracking_recommended"]),
            "baseline_a_bin": int(r["baseline_a_bin"]),
            "archetype": str(r["archetype"]),
            "n_cdms": int(r["n_cdms_ge_2d"]),
            "reason": str(r["reason"]),
        })

    return {
        "model_version": store.bundle.model_version,
        "total_events": int(len(tm)),
        "total_positives": int(y_te.sum()),
        "default_cost_ratio": round(float(store.bundle.default_cost_ratio), 4),
        "crc_statement": store.bundle.crc_result.statement,
        "counts": {
            "MANOEUVRE": int(counts.get("MANOEUVRE", 0)),
            "REQUEST_TRACKING": int(counts.get("REQUEST_TRACKING", 0)),
            "ESCALATE": int(counts.get("ESCALATE", 0)),
            "NO_MANOEUVRE": int(counts.get("NO_MANOEUVRE", 0)),
            "DILUTION_CAUGHT": int(dec["dilution_flagged"].sum()),
        },
        "triage_summary": {
            "manoeuvre_slots_used": triage["manoeuvre_slots_used"],
            "analyst_slots_used": triage["analyst_slots_used"],
            "expected_loss_avoided_aegis": round(triage["expected_loss_avoided_aegis"], 2),
            "expected_loss_avoided_baseline": round(triage["expected_loss_avoided_baseline"] or 0.0, 2),
        },
        "presets": presets,
        "queue": queue_rows,
        "cost_curve": {
            "aegis": cc_a.to_dict(orient="records"),
            "baseline": cc_b.to_dict(orient="records"),
            "operating_point": {"cost_ratio": float(cost_ratio), "expected_cost_norm": op_cost},
        },
    }


def ui_event_replay(event_id: str, cost_ratio: float = 0.05) -> dict[str, Any]:
    """Compute step-by-step CDM replay, forecast cone, optimal stopping, physics ellipses, and SHAP."""
    store = get_store()
    uid = store.resolve_uid(event_id)
    ev = store._ev_by_uid.loc[uid]
    all_cdms = store.cdms[store.cdms["event_uid"] == uid].sort_values("time_to_tca", ascending=False).reset_index(drop=True)
    pre_cdms = all_cdms[(all_cdms["time_to_tca"] >= 2.0) & (~all_cdms["is_private_target"])].reset_index(drop=True)
    hidden_cdms = all_cdms[(all_cdms["time_to_tca"] < 2.0) | (all_cdms["is_private_target"])].reset_index(drop=True)

    steps = []
    for k in range(1, len(pre_cdms) + 1):
        sub = pre_cdms.iloc[:k].copy()
        cur = sub.iloc[-1]
        feats = build_event_features(
            sub,
            cutoff_days=float(cur["time_to_tca"]),
            include_physics=store.bundle.include_physics,
            include_mission_id=store.bundle.include_mission_id,
        )
        X = feats[store.bundle.feature_cols]
        raw_p = float(store.bundle.clf.predict_proba(X)[:, 1][0])
        cal_p = float(store.bundle.calibrator.predict_proba(np.array([raw_p]))[0])
        pred_r = float(np.clip(store.bundle.reg.predict(X)[0], -30.0, 0.0))
        spr = float(max(store.bundle.spread_reg.predict(X)[0], 0.25))
        lo, hi = store.bundle.conformal_interval.predict_interval(np.array([pred_r]), np.array([spr]))

        cfg = DecisionConfig(cost_ratio=float(cost_ratio), crc_prob_floor=store.bundle.crc_result.lambda_threshold)
        dec = decide_events(
            feats, np.array([cal_p]), np.array([pred_r]), lo, hi, config=cfg
        ).iloc[0]
        stop_info = optimal_stopping_policy_step(
            calibrated_prob=cal_p,
            interval_lo=float(lo[0]),
            interval_hi=float(hi[0]),
            time_to_tca=float(cur["time_to_tca"]),
            comb_pos_sigma_rate_per_day=float(feats["comb_pos_sigma_rate_per_day"].iloc[0]),
            dilution_flagged=bool(dec["dilution_flagged"]),
            cost_ratio=float(cost_ratio),
        )
        phy = compute_cdm_physics(cur.to_dict())

        steps.append({
            "step": k,
            "cdm_index": int(cur["cdm_index"]),
            "time_to_tca": round(float(cur["time_to_tca"]), 3),
            "risk": round(float(cur["risk"]), 3),
            "max_risk_estimate": round(float(cur["max_risk_estimate"]), 3) if np.isfinite(cur["max_risk_estimate"]) else None,
            "miss_distance_m": round(float(cur["miss_distance"]), 1),
            "comb_pos_sigma_m": round(float(feats["comb_pos_sigma_last"].iloc[0]), 1),
            "calibrated_prob": round(cal_p, 4),
            "forecast_final_risk": round(pred_r, 3),
            "interval_lo": round(float(lo[0]), 3),
            "interval_hi": round(float(hi[0]), 3),
            "action": str(dec["action"]),
            "confidence": str(dec["confidence"]),
            "dilution_flagged": bool(dec["dilution_flagged"]),
            "reason": str(dec["reason"]),
            "optimal_stopping": stop_info,
            "physics": {
                "valid": phy.valid,
                "log10_pc": round(phy.log10_pc, 3) if np.isfinite(phy.log10_pc) else None,
                "hard_body_radius_m": round(phy.hard_body_radius_m, 2) if np.isfinite(phy.hard_body_radius_m) else None,
                "miss_2d_m": [round(phy.miss_2d_m[0], 1), round(phy.miss_2d_m[1], 1)] if phy.valid else None,
                "target_ellipse": phy.target_ellipse,
                "chaser_ellipse": phy.chaser_ellipse,
                "combined_ellipse": phy.combined_ellipse,
                "approximation_note": phy.approximation_note,
            },
        })

    exp = tool_explain_event(uid, top_k=6)
    arch_row = store.archetypes_df[store.archetypes_df["event_uid"] == uid]
    archetype = str(arch_row["archetype"].iloc[0]) if not arch_row.empty else "Unknown"

    return {
        "event_uid": uid,
        "mission_id": int(ev["mission_id"]),
        "c_object_type": str(ev["c_object_type"]),
        "archetype": archetype,
        "n_pre_cutoff_cdms": len(steps),
        "steps": steps,
        "explain": exp,
        "truth": {
            "final_risk": round(float(ev["final_risk"]), 3),
            "final_time_to_tca": round(float(ev["final_time_to_tca"]), 3),
            "dangerous": bool(int(ev["dangerous"]) == 1),
            "baseline_a_action": "MANOEUVRE" if (steps and steps[-1]["risk"] >= DANGEROUS_THRESHOLD) else "NO_MANOEUVRE",
            "hidden_cdms": [
                {"time_to_tca": round(float(r["time_to_tca"]), 3), "risk": round(float(r["risk"]), 3)}
                for _, r in hidden_cdms.iterrows()
            ],
        },
    }


def ui_ops_sim(cutoff_days: float = 2.0, cost_ratio: float = 0.05) -> dict[str, Any]:
    """Two Ops Rooms live simulation data at a given lead-time clock."""
    store = get_store()
    ev = store.get_ops_sim_frame(cutoff_days)
    if ev.empty:
        return {"cutoff_days": cutoff_days, "n_events": 0}

    y = ev["dangerous"].to_numpy(int)
    b_act = (ev["last_risk"].to_numpy() >= DANGEROUS_THRESHOLD).astype(int)

    cfg = DecisionConfig(
        cost_ratio=float(cost_ratio),
        crc_prob_floor=store.bundle.crc_result.lambda_threshold,
    )
    dec = decide_events(
        ev,
        ev["cal_prob"].to_numpy(),
        ev["pred_risk"].to_numpy(),
        ev["interval_lo"].to_numpy(),
        ev["interval_hi"].to_numpy(),
        config=cfg,
        use_conformal=True,
        use_dilution_guard=True,
    )
    a_burn = (dec["action"] == "MANOEUVRE").to_numpy()
    a_esc = (dec["action"].isin(["ESCALATE", "REQUEST_TRACKING"])).to_numpy()
    a_safe = (dec["action"] == "NO_MANOEUVRE").to_numpy()

    return {
        "cutoff_days": round(float(cutoff_days), 1),
        "n_events": int(len(ev)),
        "n_positives": int(y.sum()),
        "baseline": {
            "manoeuvres": int(b_act.sum()),
            "unnecessary_manoeuvres": int(np.sum((b_act == 1) & (y == 0))),
            "missed_dangerous": int(np.sum((b_act == 0) & (y == 1))),
        },
        "aegis": {
            "autonomous_manoeuvres": int(a_burn.sum()),
            "human_escalations_or_tracking": int(a_esc.sum()),
            "cleared_safe": int(a_safe.sum()),
            "unnecessary_autonomous_burns": int(np.sum(a_burn & (y == 0))),
            "silent_missed_dangerous": int(np.sum(a_safe & (y == 1))),
        },
    }


def ui_archetypes() -> dict[str, Any]:
    """Return 2D trajectory archetype scatter points and summary stats."""
    store = get_store()
    df = store.archetypes_df
    pts = []
    for arch, g in df.groupby("archetype"):
        # Subsample negatives for fast UI scatter while keeping all positives
        pos = g[g["dangerous"] == 1]
        neg = g[g["dangerous"] == 0].head(250)
        sub = pd.concat([pos, neg], ignore_index=True)
        pts.append({
            "archetype": str(arch),
            "x": [round(float(v), 3) for v in sub["pca_x"]],
            "y": [round(float(v), 3) for v in sub["pca_y"]],
            "uids": [str(u) for u in sub["event_uid"]],
        })
    return {"series": pts, "meta": store.archetypes_meta}
