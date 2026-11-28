"""Deterministic report generator (`make report`) producing results/AEGIS_REPORT.md."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from aegis.ingest import RESULTS_DIR


def generate_report(results_dir: Path = RESULTS_DIR) -> Path:
    dq = json.loads((results_dir / "data_quality_report.json").read_text(encoding="utf-8"))
    tr = json.loads((results_dir / "train_summary.json").read_text(encoding="utf-8"))
    ev = json.loads((results_dir / "eval_results.json").read_text(encoding="utf-8"))
    ab = pd.read_csv(results_dir / "ablations.csv")

    sb = ev["scoreboard_test"]["metrics_with_95ci"]
    cov = ev["scoreboard_test"]["conformal_coverage"]
    lomo = ev["lomo_evaluation"]
    vow = pd.DataFrame(ev["value_of_waiting"])
    gal = pd.DataFrame(ev["failure_gallery"])

    def _fmt_ci(key: str) -> str:
        d = sb[key]
        return f"{d['point']:.4f} [{d['ci_low']:.4f}, {d['ci_high']:.4f}]"

    lines = [
        "# AEGIS Evaluation Report (Generated Deterministically)",
        "",
        "## 1. Dataset & Eligibility Summary",
        f"- Combined CDMs: {dq['summary']['total_cdms_combined']} across {dq['summary']['total_events_combined']} unique events (`event_uid`).",
        f"- Raw `event_id` collision fixed: {dq['summary']['raw_event_id_collision_count']} integer IDs overlapped between train and test CSVs; namespaced into `train_*` / `test_*` (`0` UID overlap).",
        f"- Eligible train events (`>= 1` CDM at `T >= 2.0d` AND final CDM `< 1.0d`): {dq['summary']['train_events_eligible_final_lt_1d']} ({dq['summary']['train_positives_eligible']} dangerous, {dq['summary']['train_positive_rate_eligible']*100:.3f}%).",
        f"- Eligible holdout test events (`test_data.csv` + `test_data_private.csv`): {dq['summary']['test_events_eligible']} ({dq['summary']['test_positives']} dangerous, {dq['summary']['test_positive_rate']*100:.3f}%).",
        "",
        "## 2. Test Holdout Scoreboard (AEGIS vs Baseline A, 95% Event-Bootstrap CIs)",
        "| Metric | Baseline A (Latest Risk >= -6) | AEGIS |",
        "| --- | --- | --- |",
        f"| Recall (dangerous) | {_fmt_ci('baseline_recall')} | {_fmt_ci('aegis_eq_recall')} |",
        f"| Missed dangerous events | {_fmt_ci('baseline_missed')} | {_fmt_ci('aegis_eq_missed')} |",
        f"| Unnecessary manoeuvres (at equal recall) | {_fmt_ci('baseline_unnecessary_manoeuvres')} | {_fmt_ci('aegis_eq_unnecessary_manoeuvres')} |",
        f"| Unnecessary manoeuvre reduction (%) | — | {_fmt_ci('unnecessary_reduction_pct')} |",
        f"| F2 Score | {_fmt_ci('baseline_f2')} | {_fmt_ci('aegis_eq_f2')} |",
        f"| PR-AUC | {_fmt_ci('baseline_pr_auc')} | {_fmt_ci('aegis_pr_auc')} |",
        f"| ROC-AUC (secondary) | {_fmt_ci('baseline_roc_auc')} | {_fmt_ci('aegis_roc_auc')} |",
        f"| Brier Score | {_fmt_ci('baseline_brier')} | {_fmt_ci('aegis_brier')} |",
        f"| Expected Calibration Error (ECE) | {_fmt_ci('baseline_ece')} | {_fmt_ci('aegis_ece')} |",
        f"| Final Log-Risk MSE (all) | {_fmt_ci('baseline_mse_all')} | {_fmt_ci('aegis_mse_all')} |",
        f"| Final Log-Risk MSE (dangerous) | {_fmt_ci('baseline_mse_dangerous')} | {_fmt_ci('aegis_mse_dangerous')} |",
        "",
        "## 3. Conformal Intervals & Risk Control",
        f"- Split conformal coverage (all test): **{cov['coverage_all']:.4f}** (mean width: {cov['mean_width_all']:.3f} log10 units).",
        f"- Split conformal coverage (dangerous test events): **{cov['coverage_dangerous']:.4f}** (n={cov['n_dangerous']}).",
        f"- Conformal Risk Control / LTT guarantee: {tr['crc_statement']}",
        "- Caveat: conformal guarantees assume exchangeability; cross-mission / prevalence shifts make empirical coverage approximate.",
        "",
        "## 4. Leave-One-Mission-Out (LOMO) Cross-Mission Generalization",
        f"- Missions evaluated: {lomo['n_missions_evaluated']}",
        f"- Mean PR-AUC: AEGIS **{lomo['mean_aegis_pr_auc']:.4f}** vs Baseline A **{lomo['mean_baseline_pr_auc']:.4f}**",
        f"- Mean MSE: AEGIS **{lomo['mean_aegis_mse']:.4f}** vs Baseline A **{lomo['mean_baseline_mse']:.4f}**",
        "",
        "## 5. Value-of-Waiting Curve",
        vow.to_markdown(index=False) if not vow.empty else "_No data_",
        "",
        "## 6. Ablation Table",
        ab.to_markdown(index=False),
        "",
        "## 7. Failure-Case Gallery",
        gal.to_markdown(index=False) if not gal.empty else "_No data_",
        "",
    ]

    out_path = results_dir / "AEGIS_REPORT.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = generate_report()
    print(f"Wrote {p}")
