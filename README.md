# AEGIS: Satellite Collision Risk Decision System

Decision-first conjunction triage, conformal risk control, probability-dilution detection, optimal-stopping policy, and grounded operator briefings built on the official **ESA Kelvins Collision Avoidance Challenge** dataset.

## Dataset & Citation
- **Source:** Official ESA Kelvins *Collision Avoidance Challenge* archive on Zenodo ([DOI: 10.5281/zenodo.4463683](https://doi.org/10.5281/zenodo.4463683), License: **CC-BY-4.0**).
- **Challenge Paper:** Thomas Uriot, Dario Izzo, Luís F. Simões, et al., *"Spacecraft collision avoidance challenge: design and results of a machine learning competition,"* *Astrodynamics*, 2022 (arXiv:2008.03069, DOI: [10.1007/s42064-021-0101-5](https://doi.org/10.1007/s42064-021-0101-5)).
- **Data Integrity Notes:**
  - `train_data.csv` (162,634 CDMs / 13,154 events) and `test_data.csv` + `test_data_private.csv` (24,484 pre-cutoff CDMs + 2,167 final `<1d` private target rows across 2,167 events) share raw integer `event_id`s `0..2166` for distinct physical encounters; `aegis/ingest.py` namespaces every event into globally unique `event_uid` (`train_*`, `test_*`).
  - Strict `T >= 2.0d` cutoff (`apply_cutoff`) is applied before any feature or baseline calculation, verified by poisoned-future-row unit tests (`tests/test_leakage.py`).
  - No calendar date columns exist in the schema; temporal validation is enforced within each event (`time_to_tca >= 2.0`) and cross-mission drift is evaluated via **Leave-One-Mission-Out (LOMO)** across 12 missions.

## Verified Holdout Results (`n = 2,167`, `150` dangerous)
See [results/AEGIS_REPORT.md](results/AEGIS_REPORT.md) for full tables with 95% event-bootstrap CIs:
- **PR-AUC:** AEGIS `0.6953 [0.6206, 0.7627]` vs Baseline A `0.6651 [0.5790, 0.7403]`
- **Unnecessary Manoeuvres at Equal Recall (`76.7%`):** AEGIS `59 [45, 74]` vs Baseline A `63 [48, 78]` (overlapping CIs — reported honestly as comparable on equal-recall count, with stronger calibration, MSE, PR-AUC, and sequential decision support)
- **Final Log-Risk MSE (all):** AEGIS `35.80 [33.00, 39.00]` vs Baseline A `92.88 [85.47, 100.00]`
- **Brier / ECE:** AEGIS `0.0512 / 0.0517` vs Baseline A `0.0571 / 0.0552`
- **Split Conformal Coverage:** `91.51%` overall (`86.00%` on dangerous events)
- **Leave-One-Mission-Out (12 missions):** Mean PR-AUC AEGIS `0.4701` vs Baseline `0.4149`; Mean MSE `39.22` vs `96.10`

## Architecture & User Flow
```
aegis/
├── ingest.py       # Raw Kelvins CSV -> Parquet, event_uid namespacing, cutoff enforcement
├── physics.py      # 3x3 RTN rotation + 2D Gaussian Pc + encounter-plane ellipses (approx.)
├── features.py     # Risk dynamics, uncertainty collapse, geometry, OD quality, physics
├── splits.py       # Grouped train_fit/val/cal split + Leave-One-Mission-Out (LOMO)
├── models.py       # Baseline A/B + LightGBM classifier, risk-weighted regressor, spread reg
├── calibrate.py    # Platt / Isotonic probability calibration + Brier/ECE/reliability
├── conformal.py    # Normalized split conformal intervals + LTT/CRC miss-rate control
├── decide.py       # Cost-sensitive 4-way actions, dilution guard, tracking, optimal stopping
├── triage.py       # Budget-constrained fleet queue + 4 trajectory archetypes (PCA/KMeans)
└── explain.py      # SHAP TreeExplainer with plain-English operational labels
eval/               # Bootstrap CI scoreboard, LOMO, Value-of-Waiting, ablations, report.py
serve/              # Shared tools_core.py, FastAPI (api.py), MCP stdio server, copilot + checker
app/dashboard.py    # 6-tab Streamlit + Plotly operational console
```

## Quickstart
```powershell
# 1. Run tests (leakage, splits, physics, decision engine, brief checker, API/MCP tools)
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"; python -m pytest -v

# 2. Launch interactive Streamlit dashboard
python -m streamlit run app/dashboard.py

# 3. Launch FastAPI server (optional)
python -m uvicorn serve.api:app --reload --port 8000

# 4. Launch MCP stdio server (optional)
python -m serve.mcp_server
```
