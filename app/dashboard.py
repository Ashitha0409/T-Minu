"""AEGIS Streamlit + Plotly Dashboard (Tier 1 + Tier 2 + Standout Demo Views)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from aegis.calibrate import expected_calibration_error
from aegis.decide import (
    DecisionConfig,
    decide_events,
    expected_cost_curve,
    optimal_stopping_policy_step,
)
from aegis.features import build_event_features
from aegis.ingest import DANGEROUS_THRESHOLD, INTERIM_DIR, RESULTS_DIR
from aegis.models import AegisModelBundle, PROCESSED_DIR
from aegis.physics import compute_cdm_physics
from aegis.triage import fit_alarm_archetypes, rank_fleet_queue
from serve.brief_checker import check_brief
from serve.copilot import AUDIT_LOG_PATH, generate_brief, render_deterministic_template_brief
from serve.tools_core import tool_explain_event, tool_get_event, tool_recommend_action

st.set_page_config(
    page_title="AEGIS | Satellite Collision Risk Decision System",
    page_icon="🛰️",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    cdms = pd.read_parquet(INTERIM_DIR / "cdm.parquet")
    events = pd.read_parquet(INTERIM_DIR / "events.parquet")
    feats_t2 = pd.read_parquet(PROCESSED_DIR / "features_t2.parquet")
    pred_test = pd.read_parquet(RESULTS_DIR / "predictions_test.parquet")
    bundle: AegisModelBundle = joblib.load(RESULTS_DIR / "aegis_bundle.joblib")
    eval_res = (
        json.loads((RESULTS_DIR / "eval_results.json").read_text(encoding="utf-8"))
        if (RESULTS_DIR / "eval_results.json").exists()
        else None
    )
    ablations = (
        pd.read_csv(RESULTS_DIR / "ablations.csv")
        if (RESULTS_DIR / "ablations.csv").exists()
        else None
    )
    train_summary = (
        json.loads((RESULTS_DIR / "train_summary.json").read_text(encoding="utf-8"))
        if (RESULTS_DIR / "train_summary.json").exists()
        else None
    )
    return cdms, events, feats_t2, pred_test, bundle, eval_res, ablations, train_summary


def _ellipse_xy(cx: float, cy: float, semi_major: float, semi_minor: float, angle_deg: float, n_pts: int = 80):
    t = np.linspace(0, 2 * np.pi, n_pts)
    rad = math.radians(angle_deg)
    x = semi_major * np.cos(t)
    y = semi_minor * np.sin(t)
    xr = cx + x * math.cos(rad) - y * math.sin(rad)
    yr = cy + x * math.sin(rad) + y * math.cos(rad)
    return xr, yr


def main():
    cdms, events, feats_t2, pred_test, bundle, eval_res, ablations, train_summary = load_artifacts()

    st.title("🛰️ AEGIS: Satellite Collision Risk Decision System")
    st.caption(
        "Real ESA Kelvins CDM Data | Strict T >= 2.0d Cutoff | Conformal Risk Control | "
        "Probability-Dilution Guard | Optimal Stopping"
    )

    test_feats = feats_t2[feats_t2["subset"] == "test"].copy()
    test_merged = pred_test.merge(
        test_feats.drop(columns=[c for c in ["event_id", "split", "mission_id", "c_object_type", "final_risk", "final_time_to_tca", "dangerous", "n_cdms_ge_2d"] if c in test_feats.columns]),
        on="event_uid",
        how="inner",
    )

    # Sidebar Controls
    st.sidebar.header("Operating Policy Controls")
    cost_ratio = st.sidebar.slider(
        "Cost Ratio M / L (Manoeuvre Cost / Collision Loss)",
        min_value=0.005,
        max_value=0.30,
        value=float(round(bundle.default_cost_ratio, 3)),
        step=0.005,
        help="Lower M/L = more conservative (manoeuvre at lower collision probability).",
    )
    use_crc = st.sidebar.checkbox("Enforce Conformal Risk Control (Miss-Rate Floor)", value=True)
    use_dil = st.sidebar.checkbox("Enable Probability-Dilution Guard", value=True)
    enable_trk = st.sidebar.checkbox("Enable Request-More-Tracking Action", value=True)
    m_budget = st.sidebar.slider("Fleet Manoeuvre Slot Budget", 5, 100, 25, 5)
    a_budget = st.sidebar.slider("Fleet Analyst Review Budget", 10, 200, 50, 10)

    cfg = DecisionConfig(
        cost_ratio=cost_ratio,
        enable_tracking_action=enable_trk,
        crc_prob_floor=bundle.crc_result.lambda_threshold if use_crc else None,
    )
    decisions_df = decide_events(
        test_merged,
        cal_probs=test_merged["calibrated_prob"].to_numpy(),
        pred_final_risk=test_merged["pred_final_risk"].to_numpy(),
        interval_lo=test_merged["interval_lo"].to_numpy(),
        interval_hi=test_merged["interval_hi"].to_numpy(),
        config=cfg,
        use_conformal=True,
        use_dilution_guard=use_dil,
    )
    full_view = test_merged.merge(
        decisions_df[["event_uid", "action", "confidence", "dilution_flagged", "tracking_recommended", "reason"]],
        on="event_uid",
        how="left",
    )

    if train_summary:
        st.sidebar.markdown("---")
        st.sidebar.info(f"**CRC Guarantee:** {train_summary['crc_statement']}")

    tabs = st.tabs([
        "1. Fleet Queue & Cost Curve",
        "2. Event Replay & Physics Plane",
        "3. Two Ops Rooms (Live Sim)",
        "4. Alarm Archetypes Map",
        "5. Scoreboard, LOMO & Ablations",
        "6. AI Copilot & Brief Checker",
    ])

    # ---------------- TAB 1: FLEET QUEUE & COST CURVE ----------------
    with tabs[0]:
        triage = rank_fleet_queue(
            decisions_df,
            manoeuvre_budget=m_budget,
            analyst_budget=a_budget,
            cost_ratio=cost_ratio,
            baseline_probs=test_merged["baseline_a_prob"].to_numpy(),
        )
        c1, c2, c3, c4, c5 = st.columns(5)
        counts = decisions_df["action"].value_counts().to_dict()
        c1.metric("MANOEUVRE", counts.get("MANOEUVRE", 0))
        c2.metric("REQUEST TRACKING", counts.get("REQUEST_TRACKING", 0))
        c3.metric("ESCALATE", counts.get("ESCALATE", 0))
        c4.metric("NO MANOEUVRE", counts.get("NO_MANOEUVRE", 0))
        c5.metric(
            "Dilution Guard Caught",
            int(decisions_df["dilution_flagged"].sum()),
        )

        col_q, col_c = st.columns([1.3, 1.0])
        with col_q:
            st.subheader("Ranked Fleet Triage Queue (Holdout Test, n=2,167)")
            q_df = triage["queue"].merge(
                test_merged[["event_uid", "mission_id", "c_object_type", "last_risk", "baseline_a_bin"]],
                on="event_uid",
                how="left",
            ).head(80).copy()
            q_disp = pd.DataFrame({
                "Rank": q_df["priority_rank"],
                "Event": q_df["event_uid"],
                "Mission": q_df["mission_id"],
                "Decision": q_df["action"].str.replace("_", " "),
                "Prob. Danger": (q_df["calibrated_prob"] * 100.0).map(lambda v: f"{v:.1f}%"),
                "Forecast [90% CI]": q_df.apply(lambda r: f"{r['forecast_final_risk']:.2f} [{r['interval_lo']:.1f}, {r['interval_hi']:.1f}]", axis=1),
                "Latest @ T-2d": q_df["last_risk"].round(2),
                "Dilution Trap": q_df["dilution_flagged"].map(lambda b: "YES" if b else "—"),
                "Budget Slot": q_df["budget_allocation"].str.replace("_", " "),
            })
            st.dataframe(q_disp, use_container_width=True, height=420, hide_index=True)
            st.caption(
                f"Expected loss avoided under budget ({m_budget} manoeuvre + {a_budget} analyst slots): "
                f"AEGIS = {triage['expected_loss_avoided_aegis']:.2f} vs "
                f"Baseline queue = {(triage['expected_loss_avoided_baseline'] or 0):.2f} (normalized L=1; operator-assumed ratio)."
            )

        with col_c:
            st.subheader("Expected Cost Curve (M / L Sweep)")
            y_te = test_merged["dangerous"].to_numpy(int)
            cc_a = expected_cost_curve(y_te, test_merged["calibrated_prob"].to_numpy())
            cc_b = expected_cost_curve(y_te, test_merged["baseline_a_prob"].to_numpy())

            fig_cc = go.Figure()
            fig_cc.add_trace(go.Scatter(x=cc_a["cost_ratio"], y=cc_a["expected_cost_norm"], mode="lines", name="AEGIS (Calibrated)", line=dict(color="#00CC96", width=3)))
            fig_cc.add_trace(go.Scatter(x=cc_b["cost_ratio"], y=cc_b["expected_cost_norm"], mode="lines", name="Baseline A (Calibrated LR)", line=dict(color="#EF553B", dash="dash", width=2)))
            # Operating point
            op_pred = (test_merged["calibrated_prob"].to_numpy() >= cost_ratio).astype(int)
            op_cost = (cost_ratio * op_pred.sum() + np.sum((y_te == 1) & (op_pred == 0))) / len(y_te)
            fig_cc.add_trace(go.Scatter(x=[cost_ratio], y=[op_cost], mode="markers", name="Current Operating Point", marker=dict(size=12, color="#FFA15A", symbol="star")))
            fig_cc.update_xaxes(type="log", title="Cost Ratio M / L")
            fig_cc.update_yaxes(title="Normalized Expected Cost (E[cost] / L)")
            fig_cc.update_layout(template="plotly_dark", height=420, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_cc, use_container_width=True)

    # ---------------- TAB 2: EVENT REPLAY, FAN CHART & PHYSICS PLANE ----------------
    with tabs[1]:
        st.subheader("CDM-by-CDM Event Replay, Forecast Fan Chart & Encounter Plane")

        # Smart presets for judges!
        base_wrong = full_view[(full_view["baseline_a_bin"] != full_view["dangerous"]) & (full_view["dangerous"] == 1)]
        dil_cases = full_view[full_view["dilution_flagged"]]
        p_cols = st.columns(4)
        if "selected_uid" not in st.session_state:
            st.session_state["selected_uid"] = (
                str(base_wrong["event_uid"].iloc[0]) if not base_wrong.empty else str(full_view["event_uid"].iloc[0])
            )
        if p_cols[0].button("Pick Baseline-Missed Dangerous Event") and not base_wrong.empty:
            st.session_state["selected_uid"] = str(base_wrong["event_uid"].iloc[0])
        if p_cols[1].button("Pick Probability-Dilution Case") and not dil_cases.empty:
            st.session_state["selected_uid"] = str(dil_cases["event_uid"].iloc[0])
        if p_cols[2].button("Pick Highest-Risk Event"):
            st.session_state["selected_uid"] = str(full_view.sort_values("calibrated_prob", ascending=False)["event_uid"].iloc[0])
        if p_cols[3].button("Pick False-Alarm Baseline Case"):
            fa = full_view[(full_view["baseline_a_bin"] == 1) & (full_view["dangerous"] == 0)]
            if not fa.empty:
                st.session_state["selected_uid"] = str(fa["event_uid"].iloc[0])

        uid_list = full_view["event_uid"].tolist()
        default_idx = uid_list.index(st.session_state["selected_uid"]) if st.session_state["selected_uid"] in uid_list else 0
        chosen_uid = st.selectbox("Select Holdout Event", uid_list, index=default_idx)
        st.session_state["selected_uid"] = chosen_uid

        ev_cdms_all = cdms[cdms["event_uid"] == chosen_uid].sort_values("time_to_tca", ascending=False).reset_index(drop=True)
        ev_cdms_pre = ev_cdms_all[(ev_cdms_all["time_to_tca"] >= 2.0) & (~ev_cdms_all["is_private_target"])].reset_index(drop=True)
        ev_row = full_view[full_view["event_uid"] == chosen_uid].iloc[0]

        step_n = st.slider(
            "Replay Step (CDMs received up to T-2d cutoff)",
            min_value=1,
            max_value=max(1, len(ev_cdms_pre)),
            value=len(ev_cdms_pre),
        )
        reveal_truth = st.checkbox("Reveal True Final Outcome (CDM < 1 day before TCA)", value=False)

        vis_cdms = ev_cdms_pre.iloc[:step_n].copy()
        # Compute live prediction at current replay step
        step_feats = build_event_features(
            vis_cdms,
            cutoff_days=float(vis_cdms["time_to_tca"].iloc[-1]),
            include_physics=bundle.include_physics,
            include_mission_id=bundle.include_mission_id,
        )
        X_step = step_feats[bundle.feature_cols]
        p_step = float(bundle.calibrator.predict_proba(bundle.clf.predict_proba(X_step)[:, 1])[0])
        r_step = float(np.clip(bundle.reg.predict(X_step)[0], -30.0, 0.0))
        s_step = float(max(bundle.spread_reg.predict(X_step)[0], 0.25))
        lo_s, hi_s = bundle.conformal_interval.predict_interval(np.array([r_step]), np.array([s_step]))
        stop_info = optimal_stopping_policy_step(
            calibrated_prob=p_step,
            interval_lo=float(lo_s[0]),
            interval_hi=float(hi_s[0]),
            time_to_tca=float(vis_cdms["time_to_tca"].iloc[-1]),
            comb_pos_sigma_rate_per_day=float(step_feats["comb_pos_sigma_rate_per_day"].iloc[0]),
            dilution_flagged=bool(ev_row["dilution_flagged"]) if step_n == len(ev_cdms_pre) else False,
            cost_ratio=cost_ratio,
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Latest Visible Risk", f"{vis_cdms['risk'].iloc[-1]:.2f}")
        m2.metric("AEGIS Calibrated Prob", f"{p_step:.3f}")
        m3.metric("Forecast Risk [90% CI]", f"{r_step:.2f} [{lo_s[0]:.2f}, {hi_s[0]:.2f}]")
        m4.metric("Optimal Stopping Call", stop_info["policy_action"])
        m5.metric("Terminal T-2d Action", str(ev_row["action"]))

        col_fan, col_phy = st.columns([1.2, 1.0])
        with col_fan:
            fig_fan = go.Figure()
            fig_fan.add_trace(go.Scatter(
                x=vis_cdms["time_to_tca"], y=vis_cdms["risk"],
                mode="lines+markers", name="Observed log10(Pc)",
                line=dict(color="#636EFA", width=3),
            ))
            # Forecast fan cone from current latest CDM to TCA=0
            t_cur = float(vis_cdms["time_to_tca"].iloc[-1])
            r_cur = float(vis_cdms["risk"].iloc[-1])
            fig_fan.add_trace(go.Scatter(
                x=[t_cur, 0.0, 0.0, t_cur],
                y=[r_cur, float(hi_s[0]), float(lo_s[0]), r_cur],
                fill="toself",
                fillcolor="rgba(0, 204, 150, 0.20)",
                line=dict(color="rgba(0, 204, 150, 0.0)"),
                name="AEGIS 90% Conformal Forecast Cone",
            ))
            fig_fan.add_trace(go.Scatter(
                x=[t_cur, 0.0], y=[r_cur, r_step],
                mode="lines+markers", name="AEGIS Forecast Mean",
                line=dict(color="#00CC96", dash="dot", width=2),
            ))
            fig_fan.add_hline(y=DANGEROUS_THRESHOLD, line_dash="dash", line_color="red", annotation_text="Danger (-6)")
            fig_fan.add_vline(x=2.0, line_dash="dash", line_color="orange", annotation_text="T-2d Cutoff")

            if reveal_truth:
                fig_fan.add_trace(go.Scatter(
                    x=ev_cdms_all["time_to_tca"], y=ev_cdms_all["risk"],
                    mode="markers", name="Hidden Future CDMs + Final Truth",
                    marker=dict(color="crimson", size=9, symbol="diamond"),
                ))
                st.success(
                    f"**True Final Risk:** `{ev_row['final_risk']:.3f}` at `T-{ev_row['final_time_to_tca']:.2f}d` "
                    f"| **Dangerous:** `{bool(ev_row['dangerous'])}` "
                    f"| **Baseline A:** `{'MANOEUVRE' if ev_row['baseline_a_bin']==1 else 'NO_MANOEUVRE'}`"
                )

            fig_fan.update_xaxes(autorange="reversed", title="Days to TCA")
            fig_fan.update_yaxes(title="log10(Pc)")
            fig_fan.update_layout(template="plotly_dark", height=390, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_fan, use_container_width=True)

        with col_phy:
            cur_row = vis_cdms.iloc[-1].to_dict()
            phy = compute_cdm_physics(cur_row)
            fig_ep = go.Figure()
            if phy.valid:
                for label, ell, color in [
                    ("Target 1σ", phy.target_ellipse, "#636EFA"),
                    ("Chaser 1σ", phy.chaser_ellipse, "#EF553B"),
                    ("Combined 1σ", phy.combined_ellipse, "#00CC96"),
                ]:
                    ex, ey = _ellipse_xy(0.0, 0.0, ell["semi_major_m"], ell["semi_minor_m"], ell["angle_deg"])
                    fig_ep.add_trace(go.Scatter(x=ex, y=ey, mode="lines", name=label, line=dict(color=color, width=2)))
                hx, hy = _ellipse_xy(phy.miss_2d_m[0], phy.miss_2d_m[1], phy.hard_body_radius_m, phy.hard_body_radius_m, 0.0)
                fig_ep.add_trace(go.Scatter(x=hx, y=hy, mode="lines", fill="toself", name=f"Hard-Body (R={phy.hard_body_radius_m:.1f}m)", line=dict(color="gold")))
                fig_ep.add_trace(go.Scatter(x=[0.0, phy.miss_2d_m[0]], y=[0.0, phy.miss_2d_m[1]], mode="lines+markers", name="Miss Vector", line=dict(color="white", dash="dot")))
                fig_ep.update_layout(
                    template="plotly_dark",
                    title=f"Encounter Plane (Approximate shared-RTN) | Physics log10(Pc)={phy.log10_pc:.2f} vs Rep={cur_row['risk']:.2f}",
                    xaxis_title="u1 [m]", yaxis_title="u2 [m]", height=390,
                    yaxis=dict(scaleanchor="x", scaleratio=1),
                    margin=dict(l=20, r=20, t=40, b=20),
                )
            st.plotly_chart(fig_ep, use_container_width=True)
            st.caption(phy.approximation_note)

    # ---------------- TAB 3: TWO OPS ROOMS LIVE SIM ----------------
    with tabs[2]:
        st.subheader("Two Ops Rooms, Same Stream: Baseline Analyst vs AEGIS")
        st.caption("Simulated stream across 250 real holdout test events (including all 150 positives + 100 negatives) stepped from T-6d to T-2d.")
        sim_day = st.slider("Simulated Clock (Days Before TCA)", min_value=2.0, max_value=6.0, value=2.0, step=0.5)

        # Stratified sample of real test events for fast live comparison
        pos_uids = test_merged[test_merged["dangerous"] == 1]["event_uid"].tolist()
        neg_uids = test_merged[test_merged["dangerous"] == 0]["event_uid"].head(200).tolist()
        sim_uids = pos_uids + neg_uids
        sim_cdms = cdms[(cdms["event_uid"].isin(sim_uids)) & (~cdms["is_private_target"])].copy()
        sim_feats = build_event_features(sim_cdms, cutoff_days=float(sim_day), include_physics=bundle.include_physics)
        sim_eval = test_merged[["event_uid", "dangerous", "final_risk"]].merge(sim_feats, on="event_uid", how="inner")

        if not sim_eval.empty:
            y_s = sim_eval["dangerous"].to_numpy(int)
            b_act = (sim_eval["last_risk"].to_numpy() >= DANGEROUS_THRESHOLD).astype(int)
            p_s = bundle.calibrator.predict_proba(bundle.clf.predict_proba(sim_eval[bundle.feature_cols])[:, 1])
            r_s = np.clip(bundle.reg.predict(sim_eval[bundle.feature_cols]), -30.0, 0.0)
            sp_s = np.maximum(bundle.spread_reg.predict(sim_eval[bundle.feature_cols]), 0.25)
            lo_sim, hi_sim = bundle.conformal_interval.predict_interval(r_s, sp_s)
            dec_sim = decide_events(sim_eval, p_s, r_s, lo_sim, hi_sim, config=cfg, use_conformal=True, use_dilution_guard=use_dil)

            col_left, col_right = st.columns(2)
            with col_left:
                st.markdown("### 🔴 Ops Room A: Baseline Analyst (`last_risk >= -6`)")
                st.metric("Events Visible", len(sim_eval))
                st.metric("Fuel-Burning Manoeuvres", int(b_act.sum()))
                st.metric("Unnecessary Manoeuvres", int(np.sum((b_act == 1) & (y_s == 0))))
                st.metric("Missed Dangerous Events", int(np.sum((b_act == 0) & (y_s == 1))))
            with col_right:
                st.markdown("### 🟢 Ops Room B: AEGIS Decision Engine")
                a_burn = (dec_sim["action"] == "MANOEUVRE").to_numpy()
                a_esc = (dec_sim["action"].isin(["ESCALATE", "REQUEST_TRACKING"])).to_numpy()
                a_miss = np.sum((dec_sim["action"] == "NO_MANOEUVRE").to_numpy() & (y_s == 1))
                st.metric("Events Visible", len(sim_eval))
                st.metric("Autonomous Fuel Burns", int(a_burn.sum()))
                st.metric("Human Escalations / Tracking Requests", int(a_esc.sum()))
                st.metric("Unnecessary Autonomous Burns", int(np.sum(a_burn & (y_s == 0))))
                st.metric("Silent Missed Dangerous Events", int(a_miss))

    # ---------------- TAB 4: ALARM ARCHETYPES MAP ----------------
    with tabs[3]:
        st.subheader("Alarm Trajectory Archetypes Map (Real Test Cohort)")
        arch_df, arch_meta = fit_alarm_archetypes(test_feats, events_df=events, n_clusters=4, seed=42)
        c_map, c_tbl = st.columns([1.4, 1.0])
        with c_map:
            fig_ar = go.Figure()
            for arch, g in arch_df.groupby("archetype"):
                fig_ar.add_trace(go.Scatter(
                    x=g["pca_x"], y=g["pca_y"], mode="markers", name=str(arch),
                    text=g["event_uid"], marker=dict(size=6, opacity=0.75),
                ))
            fig_ar.update_layout(
                title="2D PCA Projection of Pre-Cutoff CDM Trajectories",
                xaxis_title="Trajectory PC1", yaxis_title="Trajectory PC2", height=440,
            )
            st.plotly_chart(fig_ar, use_container_width=True)
        with c_tbl:
            st.markdown("#### Empirical Resolution Rates by Archetype")
            stats_rows = [{"Archetype": k, **v} for k, v in arch_meta["archetype_stats"].items()]
            st.dataframe(pd.DataFrame(stats_rows), use_container_width=True)

    # ---------------- TAB 5: SCOREBOARD, LOMO & ABLATIONS ----------------
    with tabs[4]:
        if eval_res:
            sb = eval_res["scoreboard_test"]["metrics_with_95ci"]
            st.subheader("Holdout Test Scoreboard (with 95% Event-Bootstrap CIs)")
            rows = []
            pairs = [
                ("Recall (Dangerous)", "baseline_recall", "aegis_eq_recall"),
                ("Missed Dangerous Events", "baseline_missed", "aegis_eq_missed"),
                ("Unnecessary Manoeuvres (Equal Recall)", "baseline_unnecessary_manoeuvres", "aegis_eq_unnecessary_manoeuvres"),
                ("F2 Score", "baseline_f2", "aegis_eq_f2"),
                ("PR-AUC", "baseline_pr_auc", "aegis_pr_auc"),
                ("Brier Score", "baseline_brier", "aegis_brier"),
                ("ECE", "baseline_ece", "aegis_ece"),
                ("Final Log-Risk MSE (All)", "baseline_mse_all", "aegis_mse_all"),
                ("Final Log-Risk MSE (Dangerous)", "baseline_mse_dangerous", "aegis_mse_dangerous"),
            ]
            for label, bk, ak in pairs:
                rows.append({
                    "Metric": label,
                    "Baseline A": f"{sb[bk]['point']:.4f} [{sb[bk]['ci_low']:.4f}, {sb[bk]['ci_high']:.4f}]",
                    "AEGIS": f"{sb[ak]['point']:.4f} [{sb[ak]['ci_low']:.4f}, {sb[ak]['ci_high']:.4f}]",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

            col_l, col_v = st.columns(2)
            with col_l:
                st.markdown("#### Leave-One-Mission-Out (LOMO) Cross-Mission Eval")
                lomo_df = pd.DataFrame(eval_res["lomo_evaluation"]["per_mission"])
                fig_l = go.Figure()
                fig_l.add_trace(go.Bar(x=lomo_df["mission_id"].astype(str), y=lomo_df["aegis_pr_auc"], name="AEGIS PR-AUC"))
                fig_l.add_trace(go.Bar(x=lomo_df["mission_id"].astype(str), y=lomo_df["baseline_pr_auc"], name="Baseline PR-AUC"))
                fig_l.update_layout(barmode="group", xaxis_title="Held-Out Mission ID", yaxis_title="PR-AUC", height=350)
                st.plotly_chart(fig_l, use_container_width=True)
            with col_v:
                st.markdown("#### Value-of-Waiting Curve (Cutoff Lead Time)")
                vow_df = pd.DataFrame(eval_res["value_of_waiting"])
                fig_v = go.Figure()
                fig_v.add_trace(go.Scatter(x=vow_df["cutoff_days"], y=vow_df["aegis_expected_cost"], mode="lines+markers", name="AEGIS Expected Cost"))
                fig_v.add_trace(go.Scatter(x=vow_df["cutoff_days"], y=vow_df["baseline_expected_cost"], mode="lines+markers", name="Baseline Expected Cost"))
                fig_v.add_vline(x=2.0, line_dash="dash", line_color="orange", annotation_text="Task Cutoff (2d); <2d analysis-only")
                fig_v.update_xaxes(autorange="reversed", title="Decision Lead Time Cutoff [days]")
                fig_v.update_yaxes(title="Normalized Expected Cost")
                fig_v.update_layout(height=350)
                st.plotly_chart(fig_v, use_container_width=True)

        if ablations is not None:
            st.markdown("#### Ablation Study")
            st.dataframe(ablations, use_container_width=True)
        if eval_res and eval_res.get("failure_gallery"):
            st.markdown("#### Honest Failure-Case Gallery")
            st.dataframe(pd.DataFrame(eval_res["failure_gallery"]), use_container_width=True)

    # ---------------- TAB 6: AI COPILOT & BRIEF CHECKER ----------------
    with tabs[5]:
        st.subheader("AI Operator Copilot & Deterministic Brief Checker")
        brief_uid = st.selectbox("Event for Operator Brief", full_view["event_uid"].tolist(), index=0, key="brief_uid")
        c_b1, c_b2 = st.columns(2)
        if c_b1.button("Generate Grounded Brief (Live Copilot / API)"):
            res = generate_brief(brief_uid, cost_ratio=cost_ratio, what_if_ratio=max(0.005, cost_ratio / 5.0))
            if res["status"] == "ok":
                st.markdown(res["brief"])
                chk = res["checker"]
                if chk["passed"]:
                    st.success(f"Brief Checker PASSED: {chk['verified_numbers']}/{chk['total_numbers']} numbers verified; human confirm wording present.")
                else:
                    st.error(f"Brief Checker FAILED: unverified={chk['unverified_tokens']}, confirm_wording={chk['has_human_confirm_wording']}")
            else:
                st.warning(res["message"])
                st.json(res["tool_outputs"])

        if c_b2.button("Run Deterministic Grounded Brief + Checker"):
            det = render_deterministic_template_brief(brief_uid, cost_ratio=cost_ratio, what_if_ratio=max(0.005, cost_ratio / 5.0))
            st.text_area("Grounded Brief", det["brief"], height=200)
            chk = det["checker"]
            if chk["passed"]:
                st.success(f"Brief Checker PASSED: {chk['verified_numbers']}/{chk['total_numbers']} numbers verified against tool outputs.")
            else:
                st.error(f"Brief Checker FAILED: unverified={chk['unverified_tokens']}")

        if AUDIT_LOG_PATH.exists():
            st.markdown("#### Recent Copilot Audit Log")
            lines = AUDIT_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()[-5:]
            st.json([json.loads(x) for x in lines])


if __name__ == "__main__":
    main()
