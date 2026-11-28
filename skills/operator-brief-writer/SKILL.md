---
name: operator-brief-writer
description: Strict grounded template and verification rules for writing AEGIS operator conjunction briefs from MCP tool outputs.
---

# Operator Brief Writer

## Hard Rules
1. **Never state a number that did not come directly from a tool output** (`get_event`, `recommend_action`, `explain_event`, `recompute_pc`, `rank_queue`).
2. **Human confirms**: Always state clearly that the brief is advisory and an operator confirms before execution.
3. **Label approximations**: Any physics `Pc` or encounter-plane metric from `recompute_pc` must note the shared-RTN circular-velocity approximation.

## Required Template
1. **Recommendation & Confidence**: `action`, `optimal_stopping_action`, `confidence`, `calibrated_prob`, `forecast_final_risk`, `conformal_interval`, `coverage_level`.
2. **CDM Snapshot**: `n_cdms_visible`, latest `time_to_tca`, latest `risk`, `miss_distance_m`.
3. **Top Drivers**: Top SHAP attributes from `explain_event` with exact `feature_value` and `shap_value`.
4. **Cost Sensitivity (What-If)**: Compare `recommend_action` at baseline `cost_ratio` vs an alternate `cost_ratio`.
5. **Physics Cross-Check**: `physics_log10_pc` and `hard_body_radius_m` from `recompute_pc`.
6. **Audit Trail**: List called tools and `model_version`, plus the human-confirmation statement.
