"""
Part 3 (Step 2): Ghost Population Trend Decomposition, Counterfactual Attribution
& Site-Level Value-of-Information (VoI) Priority Scoring (100% Offline).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def _minmax(s: pd.Series) -> pd.Series:
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-9:
        return pd.Series(np.zeros(len(s)), index=s.index, dtype=float)
    return (s - lo) / (hi - lo)


def _classify_trajectory(row: pd.Series) -> Tuple[str, str]:
    """Mutually exclusive trend classifier + concise ecological explanation."""
    dp = float(row["delta_p"])
    p_loss = float(row["p_loss"])
    p_gain = float(row["p_gain"])
    p_w0 = float(row["p_w0"])
    p_w3 = float(row["p_w3"])
    dna = float(row["delta_naive_any"])
    dnr = float(row["delta_naive_rate"])
    deff = float(row["delta_effort"])
    dout = float(row["delta_outage_rate"])
    dnoise = float(row["delta_noise"])
    df2 = float(row["delta_f2_frac"])
    dcan = float(row["delta_canopy"])
    ddist = float(row["delta_disturbance"])

    if dp <= -0.20 or p_loss >= 0.40:
        return (
            "GENUINE_LOCAL_EXTINCTION",
            f"True habitat-driven loss (dp={dp:+.2f}, p_loss={p_loss:.2f}): canopy {dcan:+.2f}, disturbance {ddist:+.2f}.",
        )

    is_not_extinct = (dp > -0.15) and (p_w3 >= 0.45)
    naive_dropped = (dna <= -0.5) or (dnr <= -0.05)
    sampling_degraded = (deff <= -0.15) or (dout >= 0.08) or (dnoise >= 0.08)
    if is_not_extinct and naive_dropped and sampling_degraded:
        return (
            "GHOST_POPULATION",
            f"Ghost population: effort {deff:+.0%}, outages {dout:+.0%}, noise {dnoise:+.2f}, but posterior presence remains {p_w3:.2f}.",
        )

    naive_surged = (dna >= 0.5) or (dnr >= 0.04)
    if naive_surged and (df2 >= 0.25) and (dp <= 0.08):
        return (
            "PHANTOM_BOOM",
            f"Phantom boom: {df2:+.0%} Firmware F2 rollout inflated naive detections ({dnr:+.2f}) while true occupancy stayed flat (dp={dp:+.2f}).",
        )

    if dp >= 0.20 or p_gain >= 0.40:
        return (
            "GENUINE_RECOVERY",
            f"Genuine colonization/recovery (dp={dp:+.2f}, p_gain={p_gain:.2f}): canopy {dcan:+.2f}, disturbance {ddist:+.2f}.",
        )

    if p_w0 >= 0.50 and p_w3 >= 0.50:
        return (
            "STABLE_PRESENT",
            f"Stable persistence across W0->W3 (p_w0={p_w0:.2f}, p_w3={p_w3:.2f}).",
        )

    return (
        "STABLE_ABSENT",
        f"Consistent low/absent occupancy across W0->W3 (p_w0={p_w0:.2f}, p_w3={p_w3:.2f}).",
    )


def run_trend_decomposition(
    cache_dir: str | Path = "data/ghost_population/cleaned",
) -> Dict[str, Any]:
    """
    Compute 1,200 site x species trend trajectories, regional/species counterfactual
    bias decomposition, CAL extinction validation, and 120 site VoI priority scores.
    """
    cdir = Path(cache_dir)
    post = pd.read_parquet(cdir / "occupancy_posteriors.parquet")
    sites = pd.read_parquet(cdir / "sites.parquet")
    habitat = pd.read_parquet(cdir / "habitat_by_wave.parquet")
    surveys = pd.read_parquet(cdir / "surveys.parquet")

    # Survey-level effort & outage summary per (site_id, wave)
    surv_sw = surveys.groupby(["site_id", "wave"], as_index=False).agg(
        effort_mean=("effort_fraction", "mean"),
        outage_rate=("is_sensor_outage", "mean"),
        noise_mean=("noise_index", "mean"),
        f2_frac=("firmware", lambda s: float((s == "F2").mean())),
    )
    sw_meta = habitat[["site_id", "wave", "canopy_fraction", "disturbance_index", "fragmentation"]].merge(
        surv_sw, on=["site_id", "wave"], how="left"
    )

    w0_post = post[post["wave"] == "W0"].merge(sw_meta[sw_meta["wave"] == "W0"], on=["site_id", "wave"], how="left")
    w3_post = post[post["wave"] == "W3"].merge(sw_meta[sw_meta["wave"] == "W3"], on=["site_id", "wave"], how="left")

    traj = w0_post[
        [
            "site_id",
            "region",
            "split",
            "species_id",
            "guild",
            "conservation_weight",
            "p_occupied",
            "naive_detection_rate",
            "naive_any_detected",
            "occupied_true",
            "effort_mean",
            "outage_rate",
            "f2_frac",
            "noise_mean",
            "canopy_fraction",
            "disturbance_index",
            "fragmentation",
        ]
    ].rename(
        columns={
            "p_occupied": "p_w0",
            "naive_detection_rate": "naive_rate_w0",
            "naive_any_detected": "naive_any_w0",
            "occupied_true": "occupied_true_w0",
            "effort_mean": "effort_w0",
            "outage_rate": "outage_w0",
            "f2_frac": "f2_w0",
            "noise_mean": "noise_w0",
            "canopy_fraction": "canopy_w0",
            "disturbance_index": "disturb_w0",
            "fragmentation": "frag_w0",
        }
    )

    w3_cols = w3_post[
        [
            "site_id",
            "species_id",
            "p_occupied",
            "entropy",
            "epistemic_std",
            "naive_detection_rate",
            "naive_any_detected",
            "occupied_true",
            "effort_mean",
            "outage_rate",
            "f2_frac",
            "noise_mean",
            "canopy_fraction",
            "disturbance_index",
            "fragmentation",
        ]
    ].rename(
        columns={
            "p_occupied": "p_w3",
            "entropy": "entropy_w3",
            "epistemic_std": "epistemic_std_w3",
            "naive_detection_rate": "naive_rate_w3",
            "naive_any_detected": "naive_any_w3",
            "occupied_true": "occupied_true_w3",
            "effort_mean": "effort_w3",
            "outage_rate": "outage_w3",
            "f2_frac": "f2_w3",
            "noise_mean": "noise_w3",
            "canopy_fraction": "canopy_w3",
            "disturbance_index": "disturb_w3",
            "fragmentation": "frag_w3",
        }
    )

    traj = traj.merge(w3_cols, on=["site_id", "species_id"], how="inner")
    assert len(traj) == 1200

    traj["delta_p"] = traj["p_w3"] - traj["p_w0"]
    traj["p_loss"] = traj["p_w0"] * (1.0 - traj["p_w3"])
    traj["p_gain"] = (1.0 - traj["p_w0"]) * traj["p_w3"]
    traj["delta_naive_rate"] = traj["naive_rate_w3"] - traj["naive_rate_w0"]
    traj["delta_naive_any"] = traj["naive_any_w3"] - traj["naive_any_w0"]
    traj["bias_gap"] = traj["delta_naive_any"] - traj["delta_p"]

    traj["delta_effort"] = traj["effort_w3"] - traj["effort_w0"]
    traj["delta_outage_rate"] = traj["outage_w3"] - traj["outage_w0"]
    traj["delta_f2_frac"] = traj["f2_w3"] - traj["f2_w0"]
    traj["delta_noise"] = traj["noise_w3"] - traj["noise_w0"]
    traj["delta_canopy"] = traj["canopy_w3"] - traj["canopy_w0"]
    traj["delta_disturbance"] = traj["disturb_w3"] - traj["disturb_w0"]
    traj["delta_fragmentation"] = traj["frag_w3"] - traj["frag_w0"]

    cats_expl = traj.apply(_classify_trajectory, axis=1)
    traj["trend_category"] = [c for c, _ in cats_expl]
    traj["ecological_explanation"] = [e for _, e in cats_expl]

    # B. Regional & Species Counterfactual Attribution
    def _agg_regional(df_in: pd.DataFrame, group_cols: List[str]) -> List[Dict[str, Any]]:
        agg = df_in.groupby(group_cols, as_index=False).agg(
            n_trajectories=("site_id", "count"),
            p_w0_mean=("p_w0", "mean"),
            p_w3_mean=("p_w3", "mean"),
            true_ecological_delta=("delta_p", "mean"),
            naive_any_w0_mean=("naive_any_w0", "mean"),
            naive_any_w3_mean=("naive_any_w3", "mean"),
            naive_observed_delta=("delta_naive_any", "mean"),
            observation_bias_delta=("bias_gap", "mean"),
            n_extinction=("trend_category", lambda s: int((s == "GENUINE_LOCAL_EXTINCTION").sum())),
            n_ghost=("trend_category", lambda s: int((s == "GHOST_POPULATION").sum())),
            n_phantom=("trend_category", lambda s: int((s == "PHANTOM_BOOM").sum())),
            n_recovery=("trend_category", lambda s: int((s == "GENUINE_RECOVERY").sum())),
        )
        return agg.round(4).to_dict(orient="records")

    reg_by_split = _agg_regional(traj, ["split", "region"])
    reg_all = _agg_regional(traj, ["region"])
    by_species = _agg_regional(traj, ["species_id", "guild"])

    # CAL Ground-Truth Extinction Validation (W0==1 & W3==0)
    cal_traj = traj[traj["split"] == "CAL"].copy()
    y_ext_true = ((cal_traj["occupied_true_w0"] == 1) & (cal_traj["occupied_true_w3"] == 0)).astype(int).values
    y_ext_pred = (cal_traj["trend_category"] == "GENUINE_LOCAL_EXTINCTION").astype(int).values
    cal_ext_metrics = {
        "n_true_extinctions": int(y_ext_true.sum()),
        "n_predicted_extinctions": int(y_ext_pred.sum()),
        "extinction_roc_auc": round(float(roc_auc_score(y_ext_true, cal_traj["p_loss"].values)), 4),
        "extinction_precision": round(float(precision_score(y_ext_true, y_ext_pred, zero_division=0)), 4),
        "extinction_recall": round(float(recall_score(y_ext_true, y_ext_pred, zero_division=0)), 4),
        "extinction_f1": round(float(f1_score(y_ext_true, y_ext_pred, zero_division=0)), 4),
    }

    cal_reg_gt = cal_traj.groupby("region", as_index=False).agg(
        gt_delta=("occupied_true_w3", lambda s: float(s.mean()))
    )
    cal_reg_w0 = cal_traj.groupby("region", as_index=False)["occupied_true_w0"].mean()
    cal_reg_pred = cal_traj.groupby("region", as_index=False)["delta_p"].mean()
    mae_df = cal_reg_gt.merge(cal_reg_w0, on="region").merge(cal_reg_pred, on="region")
    mae_df["gt_true_delta"] = mae_df["gt_delta"] - mae_df["occupied_true_w0"]
    cal_ext_metrics["regional_trend_mae"] = round(float(np.abs(mae_df["delta_p"] - mae_df["gt_true_delta"]).mean()), 4)

    # C. Site-Level Value of Information (VoI) Priority Scoring
    traj["w_uncertainty"] = traj["conservation_weight"] * (traj["entropy_w3"] + 1.5 * traj["epistemic_std_w3"])
    traj["w_extinction"] = traj["conservation_weight"] * traj["p_loss"]
    traj["w_ghost"] = traj["conservation_weight"] * (traj["trend_category"] == "GHOST_POPULATION").astype(float)
    traj["w_phantom"] = traj["conservation_weight"] * (traj["trend_category"] == "PHANTOM_BOOM").astype(float)
    traj["w_bias_disagree"] = traj["conservation_weight"] * np.abs(traj["p_w3"] - traj["naive_any_w3"])

    site_agg = traj.groupby(["site_id", "region", "split"], as_index=False).agg(
        w3_weighted_uncertainty=("w_uncertainty", "sum"),
        weighted_extinction_risk=("w_extinction", "sum"),
        weighted_ghost_risk=("w_ghost", "sum"),
        weighted_phantom_risk=("w_phantom", "sum"),
        weighted_bias_disagreement=("w_bias_disagree", "sum"),
        outage_w3=("outage_w3", "mean"),
        delta_effort=("delta_effort", "mean"),
        f2_w3=("f2_w3", "mean"),
        n_extinctions=("trend_category", lambda s: int((s == "GENUINE_LOCAL_EXTINCTION").sum())),
        n_ghosts=("trend_category", lambda s: int((s == "GHOST_POPULATION").sum())),
        n_phantoms=("trend_category", lambda s: int((s == "PHANTOM_BOOM").sum())),
    )
    site_agg["sensor_degradation_index"] = (
        0.4 * site_agg["outage_w3"]
        + 0.3 * np.maximum(0.0, -site_agg["delta_effort"])
        + 0.3 * site_agg["f2_w3"]
    )
    site_agg = site_agg.merge(sites[["site_id", "audit_cost", "elevation_m"]], on="site_id", how="left")

    site_agg["voi_score"] = (
        0.45 * _minmax(site_agg["w3_weighted_uncertainty"])
        + 0.30 * _minmax(site_agg["weighted_extinction_risk"])
        + 0.15 * _minmax(site_agg["weighted_bias_disagreement"])
        + 0.10 * _minmax(site_agg["sensor_degradation_index"])
    ).round(6)
    site_agg["voi_per_cost"] = (site_agg["voi_score"] / site_agg["audit_cost"]).round(6)
    site_agg["priority_rank_split"] = (
        site_agg.groupby("split")["voi_score"].rank(ascending=False, method="min").astype(int)
    )
    site_agg["priority_rank_region"] = (
        site_agg.groupby(["split", "region"])["voi_score"].rank(ascending=False, method="min").astype(int)
    )
    site_agg = site_agg.sort_values(["split", "priority_rank_split"]).reset_index(drop=True)

    top10_blind = (
        site_agg[site_agg["split"] == "BLIND"]
        .sort_values("voi_score", ascending=False)
        .head(10)[
            [
                "site_id",
                "region",
                "audit_cost",
                "voi_score",
                "voi_per_cost",
                "w3_weighted_uncertainty",
                "weighted_extinction_risk",
                "n_extinctions",
                "n_ghosts",
                "n_phantoms",
            ]
        ]
        .round(4)
        .to_dict(orient="records")
    )

    summary = {
        "regional_by_split": reg_by_split,
        "regional_all": reg_all,
        "by_species": by_species,
        "cal_extinction_validation": cal_ext_metrics,
        "top_10_blind_sites": top10_blind,
        "trend_category_counts": {
            k: int(v) for k, v in traj["trend_category"].value_counts().items()
        },
    }

    traj.to_parquet(cdir / "species_site_trends.parquet", index=False)
    site_agg.to_parquet(cdir / "site_priority_scores.parquet", index=False)
    with open(cdir / "regional_trend_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {
        "trends": traj,
        "site_priorities": site_agg,
        "summary": summary,
    }
