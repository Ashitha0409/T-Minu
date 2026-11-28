"""Grouped and Leave-One-Mission-Out (LOMO) splitting utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def make_grouped_train_val_cal_split(
    events_df: pd.DataFrame,
    seed: int = 42,
    val_frac: float = 0.2,
    cal_frac: float = 0.2,
) -> pd.DataFrame:
    """Assign each eligible train event to 'train_fit', 'val', or 'cal' grouped by event_uid.

    Test events are kept strictly in 'test'. Ineligible train events are marked 'excluded'.
    """
    out = events_df.copy()
    out["subset"] = "excluded"
    out.loc[out["split"] == "test", "subset"] = "test"

    elig_mask = (out["split"] == "train") & (out["eligible"])
    elig = out.loc[elig_mask].reset_index(drop=True)
    if elig.empty:
        return out

    # Verify 1 row per event_uid before StratifiedKFold
    assert elig["event_uid"].is_unique, "events_df must have 1 row per event_uid"
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_ids = np.zeros(len(elig), dtype=int)
    for fold, (_, test_idx) in enumerate(skf.split(elig, elig["dangerous"])):
        fold_ids[test_idx] = fold

    # Fold 0 -> val (~20%), Fold 1 -> cal (~20%), Folds 2..4 -> train_fit (~60%)
    subset_map = {0: "val", 1: "cal", 2: "train_fit", 3: "train_fit", 4: "train_fit"}
    assigned = pd.Series(fold_ids).map(subset_map).to_numpy()
    out.loc[elig_mask, "subset"] = assigned

    # Verify zero group overlap
    fit_ids = set(out.loc[out["subset"] == "train_fit", "event_uid"])
    val_ids = set(out.loc[out["subset"] == "val", "event_uid"])
    cal_ids = set(out.loc[out["subset"] == "cal", "event_uid"])
    test_ids = set(out.loc[out["subset"] == "test", "event_uid"])
    assert not (fit_ids & val_ids), "Overlap between train_fit and val!"
    assert not (fit_ids & cal_ids), "Overlap between train_fit and cal!"
    assert not (val_ids & cal_ids), "Overlap between val and cal!"
    assert not ((fit_ids | val_ids | cal_ids) & test_ids), "Overlap with test!"
    return out


def iter_lomo_splits(
    events_df: pd.DataFrame,
    min_events_in_mission: int = 30,
    min_positives_in_mission: int = 1,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Yield (mission_id, train_uids, test_uids) for Leave-One-Mission-Out evaluation.

    Evaluated across eligible train+test events (or eligible train events) so every mission
    with enough events and >=1 positive tests cross-mission drift.
    """
    elig = events_df[events_df["eligible"]].copy()
    splits: list[tuple[int, np.ndarray, np.ndarray]] = []
    for mid, g in elig.groupby("mission_id"):
        if len(g) < min_events_in_mission or int(g["dangerous"].sum()) < min_positives_in_mission:
            continue
        test_uids = g["event_uid"].to_numpy()
        train_uids = elig.loc[elig["mission_id"] != mid, "event_uid"].to_numpy()
        splits.append((int(mid), train_uids, test_uids))
    return splits
