"""Fleet budget triage and alarm trajectory archetypes (Step 7.3 & Demo Wow)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def rank_fleet_queue(
    decisions_df: pd.DataFrame,
    manoeuvre_budget: int = 20,
    analyst_budget: int = 40,
    cost_ratio: float = 0.05,
    baseline_probs: np.ndarray | None = None,
) -> dict:
    """Rank fleet alerts by expected loss avoided per unit cost and allocate finite slots.

    Assumes normalized collision loss L = 1.0 and manoeuvre cost M = cost_ratio.
    Expected loss avoided per unit cost = calibrated_prob / cost_ratio.
    """
    df = decisions_df.copy()
    df["expected_loss_avoided"] = df["calibrated_prob"].astype(float)
    df["value_per_cost"] = df["expected_loss_avoided"] / max(float(cost_ratio), 1e-6)

    # Sort descending by expected loss avoided (and forecast_final_risk as tie-breaker)
    df = df.sort_values(
        ["expected_loss_avoided", "forecast_final_risk"],
        ascending=[False, False],
    ).reset_index(drop=True)
    df["priority_rank"] = np.arange(1, len(df) + 1)

    # Greedy allocation: top `manoeuvre_budget` receive manoeuvre slots;
    # next `analyst_budget` non-NO_MANOEUVRE events receive analyst review slots.
    allocations: list[str] = []
    m_used = 0
    a_used = 0
    aegis_loss_avoided = 0.0
    for _, row in df.iterrows():
        act = row["action"]
        p = float(row["expected_loss_avoided"])
        if act == "MANOEUVRE" and m_used < manoeuvre_budget:
            allocations.append("ALLOCATED_MANOEUVRE")
            m_used += 1
            aegis_loss_avoided += p
        elif act in ("MANOEUVRE", "ESCALATE", "REQUEST_TRACKING") and a_used < analyst_budget:
            allocations.append("ALLOCATED_ANALYST_REVIEW")
            a_used += 1
            aegis_loss_avoided += 0.85 * p  # human review catches escalated threats
        else:
            allocations.append("DEFERRED_OR_DISMISSED")

    df["budget_allocation"] = allocations

    # Baseline queue comparison if baseline scores/probs provided
    baseline_loss_avoided = None
    if baseline_probs is not None:
        bp = np.asarray(baseline_probs, dtype=float)
        # Baseline ranks purely by latest risk / baseline prob and uses same total slots
        total_slots = min(len(bp), manoeuvre_budget + analyst_budget)
        top_idx = np.argsort(-bp)[:total_slots]
        # Evaluate true expected loss avoided (using calibrated_prob as best risk estimate or caller can use y_true)
        p_orig = decisions_df["calibrated_prob"].to_numpy(dtype=float)
        baseline_loss_avoided = float(np.sum(p_orig[top_idx]))

    return {
        "queue": df,
        "manoeuvre_slots_used": m_used,
        "analyst_slots_used": a_used,
        "expected_loss_avoided_aegis": float(aegis_loss_avoided),
        "expected_loss_avoided_baseline": baseline_loss_avoided,
    }


ARCHETYPE_COLS = [
    "last_risk",
    "risk_slope_all",
    "comb_pos_sigma_ratio",
    "dilution_gap_last",
    "risk_volatility",
]


def fit_alarm_archetypes(
    features_df: pd.DataFrame,
    events_df: pd.DataFrame | None = None,
    n_clusters: int = 4,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Cluster pre-cutoff event trajectories into 4 operational archetypes with 2D coordinates."""
    work = features_df[["event_uid"] + ARCHETYPE_COLS].copy()
    X = work[ARCHETYPE_COLS].copy()
    medians = X.median().fillna(0.0)
    X = X.fillna(medians)
    X = X.clip(lower=-50.0, upper=50.0)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(Xs)

    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = km.fit_predict(Xs)

    work["pca_x"] = coords[:, 0]
    work["pca_y"] = coords[:, 1]
    work["cluster_id"] = labels

    # Assign human-readable names deterministically from cluster centroids
    centroids = work.groupby("cluster_id")[ARCHETYPE_COLS].mean()
    remaining = set(centroids.index.tolist())

    name_map: dict[int, str] = {}
    # 1) Highest last_risk -> Persistent High Risk
    c_high = int(centroids.loc[list(remaining), "last_risk"].idxmax())
    name_map[c_high] = "Type 1: Persistent Threat"
    remaining.remove(c_high)

    # 2) Highest dilution_gap_last -> Diluted Uncertainty Case
    c_dil = int(centroids.loc[list(remaining), "dilution_gap_last"].idxmax())
    name_map[c_dil] = "Type 2: Probability-Dilution Case"
    remaining.remove(c_dil)

    # 3) Highest risk_slope_all / volatility -> Volatile / Rising Alarm
    c_vol = int(centroids.loc[list(remaining), "risk_slope_all"].idxmax())
    name_map[c_vol] = "Type 3: Volatile / Rising Trajectory"
    remaining.remove(c_vol)

    # 4) Remaining -> Decaying / Floor Harmless
    for c_rem in remaining:
        name_map[int(c_rem)] = "Type 4: Decaying / Floor Harmless"

    work["archetype"] = work["cluster_id"].map(name_map)

    summary_stats: dict[str, dict] = {}
    if events_df is not None:
        merged = work.merge(events_df[["event_uid", "dangerous", "final_risk"]], on="event_uid", how="left")
        for arch, g in merged.groupby("archetype"):
            n_ev = len(g)
            pos_rate = float(g["dangerous"].mean()) if n_ev else 0.0
            harmless_pct = round(100.0 * (1.0 - pos_rate), 1)
            summary_stats[str(arch)] = {
                "count": int(n_ev),
                "dangerous_count": int(g["dangerous"].sum()),
                "resolves_harmless_pct": harmless_pct,
                "mean_last_risk": round(float(g["last_risk"].mean()), 2),
                "mean_dilution_gap": round(float(g["dilution_gap_last"].mean()), 2),
            }
        work["dangerous"] = merged["dangerous"].values
        work["final_risk"] = merged["final_risk"].values

    return work, {
        "name_map": name_map,
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "archetype_stats": summary_stats,
    }
