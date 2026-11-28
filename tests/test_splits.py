"""Tests for grouped splits and Leave-One-Mission-Out splits."""

import pandas as pd

from aegis.splits import iter_lomo_splits, make_grouped_train_val_cal_split


def _make_events_df() -> pd.DataFrame:
    rows = []
    for i in range(100):
        rows.append({
            "event_uid": f"train_{i}",
            "split": "train",
            "event_id": i,
            "mission_id": (i % 3) + 1,
            "final_risk": -5.0 if i % 10 == 0 else -12.0,
            "dangerous": 1 if i % 10 == 0 else 0,
            "eligible": i < 90,
        })
    for i in range(20):
        rows.append({
            "event_uid": f"test_{i}",
            "split": "test",
            "event_id": i,
            "mission_id": (i % 3) + 1,
            "final_risk": -5.5 if i % 5 == 0 else -15.0,
            "dangerous": 1 if i % 5 == 0 else 0,
            "eligible": True,
        })
    return pd.DataFrame(rows)


def test_grouped_split_disjoint_and_stratified():
    df = _make_events_df()
    split_df = make_grouped_train_val_cal_split(df, seed=42)

    fit_ids = set(split_df.loc[split_df["subset"] == "train_fit", "event_uid"])
    val_ids = set(split_df.loc[split_df["subset"] == "val", "event_uid"])
    cal_ids = set(split_df.loc[split_df["subset"] == "cal", "event_uid"])
    test_ids = set(split_df.loc[split_df["subset"] == "test", "event_uid"])

    assert not (fit_ids & val_ids)
    assert not (fit_ids & cal_ids)
    assert not (val_ids & cal_ids)
    assert not ((fit_ids | val_ids | cal_ids) & test_ids)

    assert split_df.loc[split_df["subset"] == "val", "dangerous"].sum() >= 1
    assert split_df.loc[split_df["subset"] == "cal", "dangerous"].sum() >= 1
    assert (split_df.loc[~split_df["eligible"], "subset"] == "excluded").all()


def test_lomo_splits_leave_one_mission_completely_out():
    df = _make_events_df()
    lomo = iter_lomo_splits(df, min_events_in_mission=10, min_positives_in_mission=1)
    assert len(lomo) == 3
    for mid, tr_uids, te_uids in lomo:
        assert not (set(tr_uids) & set(te_uids))
        assert (df.set_index("event_uid").loc[te_uids, "mission_id"] == mid).all()
        assert (df.set_index("event_uid").loc[tr_uids, "mission_id"] != mid).all()
