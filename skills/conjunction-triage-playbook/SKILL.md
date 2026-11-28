---
name: conjunction-triage-playbook
description: Operational playbook for reading ESA Kelvins CDM fields, interpreting AEGIS thresholds, uncertainty collapse, probability dilution, and three/four-way triage decisions.
---

# Conjunction Triage Playbook

## 1. Reading CDM Fields
- `risk`: `log10(Pc)` at CDM epoch (`-6.0` = 1 in 1,000,000; `-30.0` = ESA floor placeholder for `Pc <= 1e-30`).
- `time_to_tca`: days remaining until Time of Closest Approach (TCA). Operational decisions use CDMs at `time_to_tca >= 2.0` days.
- `t_*` vs `c_*`: target (protected ESA satellite) vs chaser (debris/conjunction partner).
- `x_span`: object **diameter** in meters (hard-body radius = `0.5 * (t_span + c_span)`).

## 2. Core Decision Signals
- **Uncertainty Collapse**: early alarms often have large position sigmas (`comb_pos_sigma_last`) that shrink as tracking improves (`comb_pos_sigma_ratio < 1.0`, negative `comb_pos_sigma_rate_per_day`), causing false alarms to decay harmlessly.
- **Probability Dilution (`dilution_flagged`)**: large covariance spreads probability density out so `risk < -6` even when miss geometry could still collide. When `max_risk_estimate >= -6.0`, `last_risk < -6.0`, `dilution_gap >= 1.5`, and `comb_pos_sigma_last >= 1000 m`, **never dismiss** — force `ESCALATE`.
- **Conformal Risk Control (CRC / LTT)**: On `n+ = 13` calibration positives, threshold `p >= 0.0018` gives a 95%-confidence conditional FNR upper bound `<= 0.25` under exchangeability (approximate under mission/prevalence drift).

## 3. Operational Actions
- `MANOEUVRE`: high confidence threat (`interval_lo >= -6.0` or expected loss exceeds cost ratio `M/L`).
- `NO_MANOEUVRE`: pessimistic conformal bound `interval_hi < -6.0`, `calibrated_prob < min(M/L, crc_lambda)`, and not dilution-flagged.
- `REQUEST_TRACKING`: interval straddles `-6.0`, `last_time_to_tca >= 2.4` days, and covariance is actively collapsing; one more tracking pass likely resolves the alarm.
- `ESCALATE`: uncertain or probability-diluted event requiring human flight-dynamics review.
