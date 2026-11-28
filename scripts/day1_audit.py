"""Day 1 Data Audit for ESA Kelvins Collision Avoidance Challenge dataset."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
INTERIM_DIR = Path("data/interim")
RESULTS_DIR = Path("results")


def inspect_zip_and_extract(zip_path: Path, extract_dir: Path) -> list[Path]:
    kelvins_dir = extract_dir / "kelvins"
    kelvins_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        print(f"Archive {zip_path.name} contains: {names}")
        for info in zf.infolist():
            if info.is_dir():
                continue
            fname = Path(info.filename).name
            if not fname:
                continue
            if "kelvins_competition_data" in info.filename or fname.endswith(".txt"):
                target = kelvins_dir / fname
                if not target.exists():
                    with zf.open(info) as src, open(target, "wb") as dst:
                        dst.write(src.read())
        # Handle nested train_data.zip
        nested = kelvins_dir / "train_data.zip"
        if nested.exists():
            with zipfile.ZipFile(nested, "r") as nzf:
                nnames = nzf.namelist()
                print(f"Nested archive train_data.zip contains: {nnames}")
                for ninfo in nzf.infolist():
                    if ninfo.is_dir():
                        continue
                    fname = Path(ninfo.filename).name
                    target = kelvins_dir / fname
                    if not target.exists():
                        with nzf.open(ninfo) as src, open(target, "wb") as dst:
                            dst.write(src.read())
    return sorted(kelvins_dir.glob("*.csv"))


def audit_dataframe(df: pd.DataFrame, name: str) -> dict:
    n_rows, n_cols = df.shape
    n_events = int(df["event_id"].nunique()) if "event_id" in df.columns else 0
    cdms_per_event = df.groupby("event_id").size() if n_events else pd.Series(dtype=int)

    missing = df.isna().mean().sort_values(ascending=False)
    missing_nonzero = {k: round(float(v), 6) for k, v in missing.items() if v > 0}

    info: dict = {
        "name": name,
        "rows": int(n_rows),
        "cols": int(n_cols),
        "unique_events": n_events,
        "cdms_per_event": {
            "min": int(cdms_per_event.min()) if len(cdms_per_event) else 0,
            "median": float(cdms_per_event.median()) if len(cdms_per_event) else 0.0,
            "mean": round(float(cdms_per_event.mean()), 3) if len(cdms_per_event) else 0.0,
            "max": int(cdms_per_event.max()) if len(cdms_per_event) else 0,
        },
        "time_to_tca_min": float(df["time_to_tca"].min()) if "time_to_tca" in df.columns else None,
        "time_to_tca_max": float(df["time_to_tca"].max()) if "time_to_tca" in df.columns else None,
        "missions": sorted([int(x) for x in df["mission_id"].dropna().unique()])
        if "mission_id" in df.columns
        else [],
        "c_object_types": df["c_object_type"].value_counts(dropna=False).to_dict()
        if "c_object_type" in df.columns
        else {},
        "missing_fraction_nonzero_count": len(missing_nonzero),
        "top_20_missing": dict(list(missing_nonzero.items())[:20]),
    }

    if "risk" in df.columns and "event_id" in df.columns and "time_to_tca" in df.columns:
        df_sorted = df.sort_values(["event_id", "time_to_tca"], ascending=[True, False])
        last_rows = df_sorted.groupby("event_id").last()
        has_pre_2d = df_sorted[df_sorted["time_to_tca"] >= 2.0]["event_id"].nunique()
        has_lt_1d = int((last_rows["time_to_tca"] < 1.0).sum())
        dangerous = last_rows["risk"] >= -6.0
        dangerous_eligible = last_rows.loc[
            last_rows.index.isin(df_sorted[df_sorted["time_to_tca"] >= 2.0]["event_id"].unique()),
            "risk",
        ] >= -6.0
        info["events_with_cdm_ge_2d"] = int(has_pre_2d)
        info["events_with_last_cdm_lt_1d"] = has_lt_1d
        info["final_risk_ge_minus6_all"] = int(dangerous.sum())
        info["final_risk_ge_minus6_rate_all"] = round(float(dangerous.mean()), 5)
        info["final_risk_ge_minus6_ge2d"] = int(dangerous_eligible.sum())
        info["final_risk_ge_minus6_rate_ge2d"] = round(float(dangerous_eligible.mean()), 5)
        info["risk_min"] = float(df["risk"].min())
        info["risk_max"] = float(df["risk"].max())

    return info


def check_physics_columns(df: pd.DataFrame) -> dict:
    required_geometry = [
        "miss_distance",
        "relative_speed",
        "relative_position_r",
        "relative_position_t",
        "relative_position_n",
        "relative_velocity_r",
        "relative_velocity_t",
        "relative_velocity_n",
    ]
    required_cov = [
        "t_sigma_r", "t_sigma_t", "t_sigma_n", "t_ct_r", "t_cn_r", "t_cn_t",
        "c_sigma_r", "c_sigma_t", "c_sigma_n", "c_ct_r", "c_cn_r", "c_cn_t",
    ]
    required_size = ["t_span", "c_span"]
    all_req = required_geometry + required_cov + required_size
    present = {col: col in df.columns for col in all_req}
    missing_rates = {
        col: round(float(df[col].isna().mean()), 5) if col in df.columns else 1.0
        for col in all_req
    }
    ranges = {}
    for col in ["t_ct_r", "t_cn_r", "t_cn_t", "c_ct_r", "c_cn_r", "c_cn_t", "t_span", "c_span", "miss_distance", "relative_speed", "max_risk_estimate", "max_risk_scaling"]:
        if col in df.columns:
            s = df[col].dropna()
            if len(s):
                ranges[col] = {
                    "min": float(s.min()),
                    "p50": float(s.median()),
                    "max": float(s.max()),
                    "na_frac": round(float(df[col].isna().mean()), 5),
                }
    go = all(present.values())
    return {
        "physics_go": go,
        "missing_rates": missing_rates,
        "ranges": ranges,
        "caveat": (
            "GO with shared-RTN-frame approximation caveat: target and chaser covariances are given in RTN "
            "without inertial-to-RTN rotation matrices (per-object attitude/ephemeris vectors absent), so "
            "combined covariance assumes aligned RTN frames and must be labeled approximate."
            if go
            else "NO-GO: required covariance or geometry columns missing."
        ),
    }


def main() -> None:
    zip_path = RAW_DIR / "Collision_Avoidance_Challenge_Dataset.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Expected {zip_path}")

    csv_files = inspect_zip_and_extract(zip_path, RAW_DIR)
    print("Extracted CSV files:", [p.name for p in csv_files])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {"files": {}}

    dfs = {}
    for csv_path in csv_files:
        print(f"Loading {csv_path.name}...")
        df = pd.read_csv(csv_path)
        dfs[csv_path.name] = df
        report["files"][csv_path.name] = audit_dataframe(df, csv_path.name)

    if "train_data.csv" in dfs:
        train_df = dfs["train_data.csv"]
        report["columns"] = list(train_df.columns)
        report["dtypes"] = {col: str(dt) for col, dt in train_df.dtypes.items()}
        report["physics_audit"] = check_physics_columns(train_df)
        report["date_columns_present"] = [
            c for c in train_df.columns if any(k in c.lower() for k in ("date", "epoch", "utc", "calendar"))
        ]

    if "train_data.csv" in dfs and "test_data.csv" in dfs:
        tr_ids = set(dfs["train_data.csv"]["event_id"].unique())
        te_ids = set(dfs["test_data.csv"]["event_id"].unique())
        report["train_test_event_overlap"] = len(tr_ids & te_ids)

    out_path = RESULTS_DIR / "day1_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps(
        {k: v for k, v in report.items() if k not in ("columns", "dtypes")},
        indent=2,
    ))


if __name__ == "__main__":
    main()
