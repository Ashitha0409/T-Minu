"""Step 1 & 2: Ingestion, validation, cutoff enforcement, and Parquet storage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

RAW_KELVINS_DIR: Final[Path] = Path("data/raw/kelvins")
INTERIM_DIR: Final[Path] = Path("data/interim")
RESULTS_DIR: Final[Path] = Path("results")

DANGEROUS_THRESHOLD: Final[float] = -6.0
DEFAULT_CUTOFF_DAYS: Final[float] = 2.0


def load_raw_kelvins(raw_dir: Path = RAW_KELVINS_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load untouched Kelvins CSV files from `raw_dir`."""
    train_df = pd.read_csv(raw_dir / "train_data.csv")
    test_df = pd.read_csv(raw_dir / "test_data.csv")
    test_private_df = pd.read_csv(raw_dir / "test_data_private.csv")
    return train_df, test_df, test_private_df


def validate_cdm_frame(df: pd.DataFrame, name: str, require_risk: bool = True) -> dict:
    """Run data integrity assertions and return summary statistics."""
    required = ["event_id", "time_to_tca", "miss_distance", "relative_speed"]
    if require_risk:
        required.append("risk")
    for col in required:
        if col not in df.columns:
            raise ValueError(f"{name}: missing required column '{col}'")

    dups = int(df.duplicated(subset=["event_id", "time_to_tca"]).sum())
    if dups > 0:
        raise ValueError(f"{name}: found {dups} duplicate (event_id, time_to_tca) rows")

    non_neg_cols = [
        "miss_distance",
        "relative_speed",
        "t_sigma_r",
        "t_sigma_t",
        "t_sigma_n",
        "c_sigma_r",
        "c_sigma_t",
        "c_sigma_n",
    ]
    neg_counts = {}
    for col in non_neg_cols:
        if col in df.columns:
            neg = int((df[col].dropna() < 0).sum())
            neg_counts[col] = neg
            if neg > 0:
                raise ValueError(f"{name}: found {neg} negative values in '{col}'")

    missing_frac = {
        col: round(float(df[col].isna().mean()), 6)
        for col in df.columns
        if df[col].isna().any()
    }
    return {
        "name": name,
        "rows": int(len(df)),
        "events": int(df["event_id"].nunique()),
        "duplicate_event_time_rows": dups,
        "negative_value_checks": neg_counts,
        "columns_with_missing": len(missing_frac),
        "missing_fractions": missing_frac,
    }


def apply_cutoff(cdms_df: pd.DataFrame, cutoff_days: float = DEFAULT_CUTOFF_DAYS) -> pd.DataFrame:
    """Strictly keep only public CDMs issued at least `cutoff_days` before TCA.

    This must be called before any feature or baseline prediction is computed.
    """
    mask = cdms_df["time_to_tca"] >= float(cutoff_days)
    if "is_private_target" in cdms_df.columns:
        mask = mask & (~cdms_df["is_private_target"].fillna(False))
    filtered = cdms_df.loc[mask].copy()
    return filtered.sort_values(["event_uid", "time_to_tca"], ascending=[True, False]).reset_index(drop=True)


def build_unified_tables(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_private_df: pd.DataFrame,
    threshold: float = DANGEROUS_THRESHOLD,
    cutoff_days: float = DEFAULT_CUTOFF_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Normalize train and test into globally unique `event_uid` tables without ID collisions."""
    val_train = validate_cdm_frame(train_df, "train_data.csv", require_risk=True)
    val_test = validate_cdm_frame(test_df, "test_data.csv", require_risk=True)
    val_test_priv = validate_cdm_frame(
        test_private_df.rename(columns={"true_risk": "risk"}),
        "test_data_private.csv",
        require_risk=True,
    )

    tr = train_df.copy()
    tr["split"] = "train"
    tr["event_id"] = tr["event_id"].astype(int)
    tr["event_uid"] = "train_" + tr["event_id"].astype(str)
    tr["is_private_target"] = False

    te = test_df.copy()
    te["split"] = "test"
    te["event_id"] = te["event_id"].astype(int)
    te["event_uid"] = "test_" + te["event_id"].astype(str)
    te["is_private_target"] = False

    tp = test_private_df.copy()
    if "true_risk" in tp.columns and "risk" not in tp.columns:
        tp = tp.rename(columns={"true_risk": "risk"})
    tp["split"] = "test"
    tp["event_id"] = tp["event_id"].astype(int)
    tp["event_uid"] = "test_" + tp["event_id"].astype(str)
    tp["is_private_target"] = True

    # Align columns cleanly
    all_cols = list(tr.columns)
    for col in all_cols:
        if col not in te.columns:
            te[col] = np.nan
        if col not in tp.columns:
            tp[col] = np.nan

    cdms = pd.concat([tr[all_cols], te[all_cols], tp[all_cols]], ignore_index=True)
    cdms = cdms.sort_values(["event_uid", "time_to_tca"], ascending=[True, False]).reset_index(drop=True)
    cdms["cdm_index"] = cdms.groupby("event_uid").cumcount()

    # Check strictly decreasing time_to_tca within every event_uid
    diffs = cdms.groupby("event_uid")["time_to_tca"].diff()
    if (diffs.dropna() >= 0).any():
        raise ValueError("Found non-decreasing time_to_tca within an event after sorting.")

    # Build event-level label table from full history (final CDM = smallest time_to_tca)
    last_rows = cdms.groupby("event_uid", as_index=False).last()
    pre_cutoff = cdms[(cdms["time_to_tca"] >= cutoff_days) & (~cdms["is_private_target"])]
    counts_all = cdms.groupby("event_uid").size().rename("n_cdms_total")
    counts_pre = pre_cutoff.groupby("event_uid").size().rename("n_cdms_ge_2d")

    events = pd.DataFrame({
        "event_uid": last_rows["event_uid"],
        "split": last_rows["split"],
        "event_id": last_rows["event_id"].astype(int),
        "mission_id": last_rows["mission_id"].astype(int),
        "c_object_type": last_rows["c_object_type"].astype(str),
        "final_risk": last_rows["risk"].astype(float),
        "final_time_to_tca": last_rows["time_to_tca"].astype(float),
        "dangerous": (last_rows["risk"] >= threshold).astype(int),
    })
    events = events.merge(counts_all, on="event_uid", how="left")
    events = events.merge(counts_pre, on="event_uid", how="left")
    events["n_cdms_ge_2d"] = events["n_cdms_ge_2d"].fillna(0).astype(int)
    events["has_cdm_ge_2d"] = events["n_cdms_ge_2d"] > 0
    events["has_final_lt_1d"] = events["final_time_to_tca"] < 1.0
    # Strict Kelvins-comparable task eligibility: at least 1 CDM >= 2d AND final outcome < 1d
    events["eligible"] = events["has_cdm_ge_2d"] & events["has_final_lt_1d"]

    tr_ev = events[events["split"] == "train"]
    te_ev = events[events["split"] == "test"]
    tr_elig = tr_ev[tr_ev["eligible"]]
    te_elig = te_ev[te_ev["eligible"]]

    quality_report = {
        "validation": {"train": val_train, "test": val_test, "test_private": val_test_priv},
        "summary": {
            "total_cdms_combined": int(len(cdms)),
            "total_events_combined": int(len(events)),
            "train_events_total": int(len(tr_ev)),
            "train_events_with_cdm_ge_2d": int(tr_ev["has_cdm_ge_2d"].sum()),
            "train_events_excluded_no_cdm_ge_2d": int((~tr_ev["has_cdm_ge_2d"]).sum()),
            "train_events_eligible_final_lt_1d": int(len(tr_elig)),
            "train_positives_total": int(tr_ev["dangerous"].sum()),
            "train_positives_eligible": int(tr_elig["dangerous"].sum()),
            "train_positive_rate_eligible": round(float(tr_elig["dangerous"].mean()), 6),
            "test_events_total": int(len(te_ev)),
            "test_events_eligible": int(len(te_elig)),
            "test_positives": int(te_elig["dangerous"].sum()),
            "test_positive_rate": round(float(te_elig["dangerous"].mean()), 6),
            "event_uid_overlap_train_test": int(
                len(set(tr_ev["event_uid"]) & set(te_ev["event_uid"]))
            ),
            "raw_event_id_collision_count": int(
                len(set(tr_ev["event_id"]) & set(te_ev["event_id"]))
            ),
        },
    }
    return cdms, events, quality_report


def run_ingestion(
    raw_dir: Path = RAW_KELVINS_DIR,
    interim_dir: Path = INTERIM_DIR,
    results_dir: Path = RESULTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run full Step 1 & Step 2 ingestion and persist Parquet + data quality report."""
    interim_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df, test_private_df = load_raw_kelvins(raw_dir)
    cdms, events, report = build_unified_tables(train_df, test_df, test_private_df)

    cdms.to_parquet(interim_dir / "cdm.parquet", index=False)
    events.to_parquet(interim_dir / "events.parquet", index=False)
    (results_dir / "data_quality_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return cdms, events, report


if __name__ == "__main__":
    _, _, rep = run_ingestion()
    print(json.dumps(rep["summary"], indent=2))
