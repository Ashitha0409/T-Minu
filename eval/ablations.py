"""Auto-generated ablation study (Section 11): feature families, class weights, calibration, augmentation, mission_id."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, mean_squared_error

from aegis.calibrate import expected_calibration_error
from aegis.ingest import INTERIM_DIR, RESULTS_DIR
from aegis.models import train_aegis_pipeline
from eval.metrics import f_beta_score, find_threshold_at_target_recall


def run_ablations(
    interim_dir: Path = INTERIM_DIR,
    processed_dir: Path = Path("data/processed"),
    results_dir: Path = RESULTS_DIR,
) -> list[dict[str, Any]]:
    """Run systematic ablation grid and save results/ablations.json & ablations.csv."""
    cdms = pd.read_parquet(interim_dir / "cdm.parquet")
    events = pd.read_parquet(interim_dir / "events.parquet")
    feats_t2 = pd.read_parquet(processed_dir / "features_t2.parquet")

    configs = [
        {"name": "full_aegis_default", "include_physics": True, "include_mission_id": False, "use_class_weight": False, "augment_cutoffs": None, "exclude_families": (), "calibrated": True},
        {"name": "no_calibration_raw", "include_physics": True, "include_mission_id": False, "use_class_weight": False, "augment_cutoffs": None, "exclude_families": (), "calibrated": False},
        {"name": "with_class_weight", "include_physics": True, "include_mission_id": False, "use_class_weight": True, "augment_cutoffs": None, "exclude_families": (), "calibrated": True},
        {"name": "with_multi_cutoff_aug", "include_physics": True, "include_mission_id": False, "use_class_weight": False, "augment_cutoffs": (2.0, 3.0, 4.0, 5.0), "exclude_families": (), "calibrated": True},
        {"name": "with_mission_id_ablation", "include_physics": True, "include_mission_id": True, "use_class_weight": False, "augment_cutoffs": None, "exclude_families": (), "calibrated": True},
        {"name": "drop_physics", "include_physics": False, "include_mission_id": False, "use_class_weight": False, "augment_cutoffs": None, "exclude_families": ("physics",), "calibrated": True},
        {"name": "drop_dynamics", "include_physics": True, "include_mission_id": False, "use_class_weight": False, "augment_cutoffs": None, "exclude_families": ("dynamics",), "calibrated": True},
        {"name": "drop_uncertainty_collapse", "include_physics": True, "include_mission_id": False, "use_class_weight": False, "augment_cutoffs": None, "exclude_families": ("uncertainty_collapse",), "calibrated": True},
        {"name": "drop_od_quality", "include_physics": True, "include_mission_id": False, "use_class_weight": False, "augment_cutoffs": None, "exclude_families": ("od_quality",), "calibrated": True},
    ]

    rows: list[dict[str, Any]] = []
    for cfg in configs:
        _, preds, _ = train_aegis_pipeline(
            cdms,
            events,
            include_physics=cfg["include_physics"],
            include_mission_id=cfg["include_mission_id"],
            use_class_weight=cfg["use_class_weight"],
            augment_cutoffs=cfg["augment_cutoffs"],
            exclude_families=cfg["exclude_families"],
            precomputed_feats_t2=feats_t2,
        )
        df_te = preds["test"]
        y = df_te["dangerous"].to_numpy(int)
        yr = df_te["final_risk"].to_numpy(float)
        probs = (
            df_te["calibrated_prob"].to_numpy(float)
            if cfg["calibrated"]
            else df_te["raw_prob"].to_numpy(float)
        )
        pred_r = df_te["pred_final_risk"].to_numpy(float)

        base_rec = float(
            np.sum((y == 1) & (df_te["baseline_a_bin"].to_numpy(int) == 1)) / max(int(y.sum()), 1)
        )
        _, eq_stats = find_threshold_at_target_recall(y, probs, base_rec)
        ece, _ = expected_calibration_error(probs, y)

        rows.append({
            "variant": cfg["name"],
            "pr_auc": round(float(average_precision_score(y, probs)), 5),
            "brier": round(float(brier_score_loss(y, probs)), 5),
            "ece": round(float(ece), 5),
            "mse_all": round(float(mean_squared_error(yr, pred_r)), 4),
            "mse_dangerous": round(float(mean_squared_error(yr[y == 1], pred_r[y == 1])), 4),
            "unnecessary_at_base_recall": int(eq_stats["unnecessary_manoeuvres"]),
            "f2_at_base_recall": round(float(eq_stats["f2"]), 4),
        })

    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(results_dir / "ablations.csv", index=False)
    (results_dir / "ablations.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


if __name__ == "__main__":
    res = run_ablations()
    print(pd.DataFrame(res).to_string(index=False))
