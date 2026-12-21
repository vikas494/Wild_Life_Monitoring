"""
Part 4: Provably Optimal Field-Verification Planner (100% Offline).
Uses scipy.optimize.milp (HiGHS exact branch-and-bound) to select optimal
monitoring sites under budget and regional coverage constraints, with
actionable ranger dispatch briefs, 5-way ablation comparison, and Pareto frontier.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp


REGIONS = ("CENTRAL", "NORTH", "SOUTH")


def _minmax(s: pd.Series) -> pd.Series:
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-9:
        return pd.Series(np.zeros(len(s)), index=s.index, dtype=float)
    return (s - lo) / (hi - lo)


def _solve_milp_binary(
    scores: np.ndarray,
    costs: np.ndarray,
    regions: np.ndarray,
    budget: float,
    min_per_region: int,
    tie_break_cost: bool = True,
) -> np.ndarray:
    """Exact 0-1 MILP maximizing sum(scores * x) subject to budget and >= min_per_region."""
    n = len(scores)
    obj = scores.astype(np.float64).copy()
    if tie_break_cost:
        obj = obj + 1e-4 * (1.0 / np.maximum(costs, 1.0))

    constraints: List[LinearConstraint] = [
        LinearConstraint(costs.reshape(1, -1), lb=-np.inf, ub=float(budget))
    ]
    for r in REGIONS:
        rmask = (regions == r).astype(np.float64).reshape(1, -1)
        constraints.append(LinearConstraint(rmask, lb=float(min_per_region), ub=np.inf))

    res = milp(
        c=-obj,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(0, 1),
        constraints=constraints,
    )
    if not res.success:
        raise ValueError(f"MILP infeasible for budget={budget}, min_per_region={min_per_region}: {res.message}")
    return (res.x >= 0.5).astype(bool)


def _build_dispatch_brief(
    site_row: pd.Series,
    site_trends: pd.DataFrame,
    species_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Build actionable ecological mission tag, top 3 target species, and protocol."""
    n_ext = int(site_row["n_extinctions"])
    n_ghost = int(site_row["n_ghosts"])
    n_phantom = int(site_row["n_phantoms"])
    w_ext = float(site_row["weighted_extinction_risk"])
    w_ghost = float(site_row["weighted_ghost_risk"])
    w_phantom = float(site_row["weighted_phantom_risk"])
    w_unc = float(site_row["w3_weighted_uncertainty"])

    if n_ext > 0 and w_ext >= max(w_ghost, w_phantom) and w_ext >= 0.35 * w_unc:
        mission_tag = "VERIFY_EXTINCTION"
    elif n_ghost > 0 and w_ghost >= w_phantom:
        mission_tag = "RECOVER_GHOST_POPULATION"
    elif n_phantom > 0 and w_phantom > 0:
        mission_tag = "AUDIT_F2_PHANTOM_BIAS"
    else:
        mission_tag = "RESOLVE_HIGH_UNCERTAINTY"

    if "audio_suitability" in site_trends.columns and "camera_suitability" in site_trends.columns:
        st = site_trends.copy()
    else:
        st = site_trends.merge(
            species_df[["species_id", "audio_suitability", "camera_suitability"]],
            on="species_id",
            how="left",
        ).copy()
    st["sp_priority"] = st["conservation_weight"] * (
        st["entropy_w3"] + st["p_loss"] + np.abs(st["bias_gap"])
    )
    top3 = st.sort_values("sp_priority", ascending=False).head(3)

    target_species: List[Dict[str, Any]] = []
    for _, sp in top3.iterrows():
        a_s = float(sp["audio_suitability"])
        c_s = float(sp["camera_suitability"])
        if a_s > c_s + 0.08:
            rec_sensor = "audio"
        elif c_s > a_s + 0.08:
            rec_sensor = "camera"
        else:
            rec_sensor = "dual_audio_camera"

        target_species.append(
            {
                "species_id": sp["species_id"],
                "guild": sp["guild"],
                "conservation_weight": int(sp["conservation_weight"]),
                "p_w0": round(float(sp["p_w0"]), 4),
                "p_w3": round(float(sp["p_w3"]), 4),
                "trend_category": sp["trend_category"],
                "entropy_w3": round(float(sp["entropy_w3"]), 4),
                "recommended_sensor": rec_sensor,
            }
        )

    sp0 = target_species[0]
    sp1 = target_species[1] if len(target_species) > 1 else None
    sp_str = f"{sp0['species_id']} ({sp0['guild']}, wt={sp0['conservation_weight']})"
    if sp1:
        sp_str += f" & {sp1['species_id']}"

    out_pct = int(round(float(site_row["outage_w3"]) * 100))
    eff_pct = int(round(float(site_row["delta_effort"]) * 100))
    f2_pct = int(round(float(site_row["f2_w3"]) * 100))
    if mission_tag == "VERIFY_EXTINCTION":
        hw_note = f"verify habitat loss & deploy {sp0['recommended_sensor']} for {sp_str}"
    elif mission_tag == "RECOVER_GHOST_POPULATION":
        if out_pct > 0:
            hw_note = f"replace degraded sensor hardware (W3 outage rate {out_pct}%) & re-survey {sp_str}"
        else:
            hw_note = f"restore survey effort ({eff_pct:+}% effort shift) & re-survey {sp_str}"
    elif mission_tag == "AUDIT_F2_PHANTOM_BIAS":
        hw_note = f"audit/calibrate Firmware F2 false positives ({f2_pct}% F2) targeting {sp_str}"
    else:
        hw_note = f"deploy {sp0['recommended_sensor']} traps to resolve high W3 uncertainty for {sp_str}"

    return {
        "primary_mission_tag": mission_tag,
        "target_species": target_species,
        "recommended_protocol": f"Deploy field team: {hw_note}.",
    }


def _summarize_selection(
    pool_df: pd.DataFrame,
    selected_mask: np.ndarray,
    strategy_name: str,
    rand_voi: Optional[float] = None,
    naive_voi: Optional[float] = None,
) -> Dict[str, Any]:
    sel = pool_df.loc[selected_mask]
    reg_counts = {r: int((sel["region"] == r).sum()) for r in REGIONS}
    total_voi = float(sel["voi_score"].sum())
    out = {
        "strategy": strategy_name,
        "sites_selected": int(len(sel)),
        "total_cost": int(sel["audit_cost"].sum()),
        "region_counts": reg_counts,
        "total_voi": round(total_voi, 4),
        "total_extinction_risk_covered": round(float(sel["weighted_extinction_risk"].sum()), 4),
        "total_uncertainty_covered": round(float(sel["w3_weighted_uncertainty"].sum()), 4),
        "total_ghost_sites_covered": int((sel["n_ghosts"] > 0).sum()),
    }
    if rand_voi is not None and rand_voi > 0:
        out["voi_gain_vs_random_pct"] = round((total_voi - rand_voi) / rand_voi * 100.0, 2)
    if naive_voi is not None and naive_voi > 0:
        out["voi_gain_vs_naive_pct"] = round((total_voi - naive_voi) / naive_voi * 100.0, 2)
    return out


def solve_field_plan(
    cache_dir: str | Path = "data/ghost_population/cleaned",
    pool: str = "BLIND",
    budget: float = 30.0,
    min_per_region: int = 2,
    w_uncertainty: float = 0.45,
    w_extinction: float = 0.30,
    w_bias_gap: float = 0.15,
    w_degradation: float = 0.10,
    _preloaded: Optional[tuple] = None,
) -> Dict[str, Any]:
    """
    Solve exact 0-1 MILP field-verification plan for the requested pool, budget,
    regional floor, and objective weights.
    """
    if _preloaded is not None:
        sites_all, trends_all, species_df = _preloaded
        sites_all = sites_all.copy()
    else:
        cdir = Path(cache_dir)
        sites_all = pd.read_parquet(cdir / "site_priority_scores.parquet")
        trends_all = pd.read_parquet(cdir / "species_site_trends.parquet")
        species_df = pd.read_parquet(cdir / "species.parquet")

    # Recompute VoI dynamically with requested weights (normalized across all 120 sites)
    w_sum = max(1e-9, w_uncertainty + w_extinction + w_bias_gap + w_degradation)
    wu, we, wb, wd = w_uncertainty / w_sum, w_extinction / w_sum, w_bias_gap / w_sum, w_degradation / w_sum
    sites_all["voi_score"] = (
        wu * _minmax(sites_all["w3_weighted_uncertainty"])
        + we * _minmax(sites_all["weighted_extinction_risk"])
        + wb * _minmax(sites_all["weighted_bias_disagreement"])
        + wd * _minmax(sites_all["sensor_degradation_index"])
    )
    sites_all["voi_per_cost"] = sites_all["voi_score"] / sites_all["audit_cost"]

    pool_u = pool.strip().upper()
    if pool_u in ("BLIND", "CAL"):
        pool_df = sites_all[sites_all["split"] == pool_u].copy().reset_index(drop=True)
    else:
        pool_df = sites_all.copy().reset_index(drop=True)

    sel_mask = _solve_milp_binary(
        scores=pool_df["voi_score"].values,
        costs=pool_df["audit_cost"].values,
        regions=pool_df["region"].values,
        budget=budget,
        min_per_region=min_per_region,
    )

    selected_df = pool_df.loc[sel_mask].sort_values(["region", "voi_score"], ascending=[True, False]).copy()
    selected_sites: List[Dict[str, Any]] = []
    for _, row in selected_df.iterrows():
        st = trends_all[trends_all["site_id"] == row["site_id"]]
        brief = _build_dispatch_brief(row, st, species_df)
        selected_sites.append(
            {
                "site_id": row["site_id"],
                "region": row["region"],
                "split": row["split"],
                "audit_cost": int(row["audit_cost"]),
                "elevation_m": int(row["elevation_m"]),
                "voi_score": round(float(row["voi_score"]), 4),
                "voi_per_cost": round(float(row["voi_per_cost"]), 4),
                "w3_weighted_uncertainty": round(float(row["w3_weighted_uncertainty"]), 4),
                "weighted_extinction_risk": round(float(row["weighted_extinction_risk"]), 4),
                "n_extinctions": int(row["n_extinctions"]),
                "n_ghosts": int(row["n_ghosts"]),
                "n_phantoms": int(row["n_phantoms"]),
                **brief,
            }
        )

    reg_counts = {r: int((selected_df["region"] == r).sum()) for r in REGIONS}
    total_cost = int(selected_df["audit_cost"].sum())
    total_voi = round(float(selected_df["voi_score"].sum()), 4)
    pool_total_voi = float(pool_df["voi_score"].sum())

    return {
        "pool": pool_u,
        "budget": budget,
        "min_per_region": min_per_region,
        "sites_selected": len(selected_sites),
        "total_cost": total_cost,
        "budget_remaining": round(float(budget - total_cost), 2),
        "region_counts": reg_counts,
        "constraints_satisfied": bool(
            total_cost <= budget and all(reg_counts[r] >= min_per_region for r in REGIONS)
        ),
        "total_voi": total_voi,
        "pct_pool_voi_captured": round(total_voi / max(1e-9, pool_total_voi) * 100.0, 2),
        "selected_sites": selected_sites,
    }


def _greedy_voi_per_cost(
    pool_df: pd.DataFrame, budget: float, min_per_region: int
) -> np.ndarray:
    """Satisfy >= min_per_region greedily by voi/cost, then fill remaining budget."""
    n = len(pool_df)
    chosen = np.zeros(n, dtype=bool)
    rem = float(budget)

    order = pool_df["voi_per_cost"].values.argsort()[::-1]
    for r in REGIONS:
        cnt = 0
        for idx in order:
            if pool_df.iloc[idx]["region"] == r and not chosen[idx]:
                c = float(pool_df.iloc[idx]["audit_cost"])
                if c <= rem:
                    chosen[idx] = True
                    rem -= c
                    cnt += 1
                    if cnt >= min_per_region:
                        break

    for idx in order:
        if not chosen[idx]:
            c = float(pool_df.iloc[idx]["audit_cost"])
            if c <= rem:
                chosen[idx] = True
                rem -= c
    return chosen


def _random_feasible_mean(
    pool_df: pd.DataFrame, budget: float, min_per_region: int, n_trials: int = 500
) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    n = len(pool_df)
    costs = pool_df["audit_cost"].values
    vois = pool_df["voi_score"].values
    exts = pool_df["weighted_extinction_risk"].values
    uncs = pool_df["w3_weighted_uncertainty"].values
    ghosts = (pool_df["n_ghosts"].values > 0).astype(int)
    regs = pool_df["region"].values

    reg_indices = {r: np.where(regs == r)[0] for r in REGIONS}
    t_voi, t_ext, t_unc, t_ghost, t_cost, t_cnt = [], [], [], [], [], []
    reg_sums = {r: 0.0 for r in REGIONS}

    for _ in range(n_trials):
        chosen = np.zeros(n, dtype=bool)
        rem = float(budget)
        # Pick min_per_region cheapest-feasible random sites per region
        for r in REGIONS:
            idxs = rng.permutation(reg_indices[r])
            picked = 0
            for idx in idxs:
                if costs[idx] <= rem:
                    chosen[idx] = True
                    rem -= costs[idx]
                    picked += 1
                    if picked >= min_per_region:
                        break
        # Fill remaining budget randomly
        for idx in rng.permutation(n):
            if not chosen[idx] and costs[idx] <= rem:
                chosen[idx] = True
                rem -= costs[idx]

        t_voi.append(float(vois[chosen].sum()))
        t_ext.append(float(exts[chosen].sum()))
        t_unc.append(float(uncs[chosen].sum()))
        t_ghost.append(int(ghosts[chosen].sum()))
        t_cost.append(float(costs[chosen].sum()))
        t_cnt.append(int(chosen.sum()))
        for r in REGIONS:
            reg_sums[r] += int(((regs == r) & chosen).sum())

    return {
        "strategy": "random_feasible_mean",
        "sites_selected": round(float(np.mean(t_cnt)), 1),
        "total_cost": round(float(np.mean(t_cost)), 1),
        "region_counts": {r: round(reg_sums[r] / n_trials, 1) for r in REGIONS},
        "total_voi": round(float(np.mean(t_voi)), 4),
        "total_extinction_risk_covered": round(float(np.mean(t_ext)), 4),
        "total_uncertainty_covered": round(float(np.mean(t_unc)), 4),
        "total_ghost_sites_covered": round(float(np.mean(t_ghost)), 1),
    }


def run_optimization_pipeline(
    cache_dir: str | Path = "data/ghost_population/cleaned",
    budget: float = 30.0,
    min_per_region: int = 2,
) -> Dict[str, Any]:
    """
    Run primary BLIND plan, secondary ALL plan, 5-way ablation comparison,
    and Pareto budget frontier, persisting CSV + JSON deliverables offline.
    """
    cdir = Path(cache_dir)
    sites_all = pd.read_parquet(cdir / "site_priority_scores.parquet")
    trends_all = pd.read_parquet(cdir / "species_site_trends.parquet")
    species_df = pd.read_parquet(cdir / "species.parquet")
    trends_enriched = trends_all.merge(
        species_df[["species_id", "audio_suitability", "camera_suitability"]],
        on="species_id",
        how="left",
    )
    pre = (sites_all, trends_enriched, species_df)

    blind_plan = solve_field_plan(cdir, pool="BLIND", budget=budget, min_per_region=min_per_region, _preloaded=pre)
    all_plan = solve_field_plan(cdir, pool="ALL", budget=budget, min_per_region=min_per_region, _preloaded=pre)

    # 5-Way Strategy Comparison on BLIND pool
    blind_df = sites_all[sites_all["split"] == "BLIND"].copy().reset_index(drop=True)

    # Naive decline score per site = sum_s w_s * max(0, -delta_naive_any)
    trends_all["naive_drop_w"] = trends_all["conservation_weight"] * np.maximum(0.0, -trends_all["delta_naive_any"])
    naive_site = trends_all.groupby("site_id", as_index=False)["naive_drop_w"].sum()
    blind_df = blind_df.merge(naive_site, on="site_id", how="left")

    m_milp = _solve_milp_binary(
        blind_df["voi_score"].values, blind_df["audit_cost"].values, blind_df["region"].values, budget, min_per_region
    )
    m_greedy = _greedy_voi_per_cost(blind_df, budget, min_per_region)
    m_naive = _solve_milp_binary(
        blind_df["naive_drop_w"].values, blind_df["audit_cost"].values, blind_df["region"].values, budget, min_per_region
    )
    m_unc = _solve_milp_binary(
        blind_df["w3_weighted_uncertainty"].values, blind_df["audit_cost"].values, blind_df["region"].values, budget, min_per_region
    )
    rand_summary = _random_feasible_mean(blind_df, budget, min_per_region, n_trials=500)
    naive_summary = _summarize_selection(blind_df, m_naive, "naive_decline_chaser")

    rand_voi = rand_summary["total_voi"]
    naive_voi = naive_summary["total_voi"]
    strategy_comparison = [
        _summarize_selection(blind_df, m_milp, "milp_optimal_bias_corrected", rand_voi, naive_voi),
        _summarize_selection(blind_df, m_greedy, "greedy_voi_per_cost", rand_voi, naive_voi),
        _summarize_selection(blind_df, m_unc, "uncertainty_only_milp", rand_voi, naive_voi),
        _summarize_selection(blind_df, m_naive, "naive_decline_chaser", rand_voi, naive_voi),
        rand_summary,
    ]

    # Budget Pareto Frontier on BLIND pool
    pareto_budgets = [12, 16, 20, 24, 28, 30, 35, 40, 45, 50]
    pareto: List[Dict[str, Any]] = []
    prev_voi, prev_cost = 0.0, 0
    for b in pareto_budgets:
        p_res = solve_field_plan(cdir, pool="BLIND", budget=float(b), min_per_region=min_per_region, _preloaded=pre)
        dc = p_res["total_cost"] - prev_cost
        dv = p_res["total_voi"] - prev_voi
        marg = round(dv / dc, 4) if dc > 0 else 0.0
        pareto.append(
            {
                "budget": b,
                "sites_selected": p_res["sites_selected"],
                "actual_cost": p_res["total_cost"],
                "total_voi": p_res["total_voi"],
                "pct_total_blind_voi_captured": p_res["pct_pool_voi_captured"],
                "marginal_voi_per_unit": marg,
            }
        )
        prev_voi, prev_cost = p_res["total_voi"], p_res["total_cost"]

    # Save judge-ready CSVs
    def _to_csv_df(plan: Dict[str, Any]) -> pd.DataFrame:
        rows = []
        for s in plan["selected_sites"]:
            sp_str = "; ".join(
                f"{t['species_id']}({t['recommended_sensor']})" for t in s["target_species"]
            )
            rows.append(
                {
                    "site_id": s["site_id"],
                    "region": s["region"],
                    "split": s["split"],
                    "audit_cost": s["audit_cost"],
                    "voi_score": s["voi_score"],
                    "voi_per_cost": s["voi_per_cost"],
                    "primary_mission_tag": s["primary_mission_tag"],
                    "target_species": sp_str,
                    "recommended_protocol": s["recommended_protocol"],
                }
            )
        return pd.DataFrame(rows)

    _to_csv_df(blind_plan).to_csv(cdir / "optimal_field_plan_blind.csv", index=False)
    _to_csv_df(all_plan).to_csv(cdir / "optimal_field_plan_all.csv", index=False)

    report = {
        "blind_plan": blind_plan,
        "all_plan": all_plan,
        "strategy_comparison": strategy_comparison,
        "pareto_frontier": pareto,
    }
    with open(cdir / "field_optimization_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
