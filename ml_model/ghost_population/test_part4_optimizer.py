"""
Part 4 Verification Test: Exact 0-1 MILP Field-Verification Optimizer.
"""

import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_model.ghost_population.site_optimizer import run_optimization_pipeline


def main() -> None:
    t0 = time.time()
    print("[1/3] Running run_optimization_pipeline()...", flush=True)
    report = run_optimization_pipeline(ROOT_DIR / "data" / "ghost_population" / "cleaned")
    elapsed = time.time() - t0
    assert elapsed < 3.0, f"Too slow: {elapsed:.2f}s"

    blind = report["blind_plan"]
    all_p = report["all_plan"]
    comp = report["strategy_comparison"]

    print(f"[2/3] Completed in {elapsed:.3f}s. Asserting MILP constraints...", flush=True)
    for label, plan in (("BLIND", blind), ("ALL", all_p)):
        assert plan["constraints_satisfied"], f"{label} plan violated constraints!"
        assert plan["total_cost"] <= 30
        for r in ("CENTRAL", "NORTH", "SOUTH"):
            assert plan["region_counts"][r] >= 2
        ids = [s["site_id"] for s in plan["selected_sites"]]
        assert len(ids) == len(set(ids)), f"Duplicate sites in {label} plan"
    assert all(s["split"] == "BLIND" for s in blind["selected_sites"])

    print("[3/3] Asserting MILP beats baselines...", flush=True)
    by_name = {c["strategy"]: c for c in comp}
    milp_voi = by_name["milp_optimal_bias_corrected"]["total_voi"]
    greedy_voi = by_name["greedy_voi_per_cost"]["total_voi"]
    naive_voi = by_name["naive_decline_chaser"]["total_voi"]
    rand_voi = by_name["random_feasible_mean"]["total_voi"]
    assert milp_voi >= greedy_voi - 1e-6
    assert milp_voi > naive_voi
    assert milp_voi > rand_voi

    print(f"\n=== OPTIMAL BLIND FIELD PLAN (Budget: {blind['total_cost']} / 30, Regions: {blind['region_counts']}) ===", flush=True)
    for s in blind["selected_sites"]:
        sp_list = ", ".join(t["species_id"] for t in s["target_species"])
        print(
            f"  {s['site_id']} | {s['region']:7s} | cost={s['audit_cost']} | VoI={s['voi_score']:.4f} | "
            f"{s['primary_mission_tag']:24s} | {sp_list}",
            flush=True,
        )

    print("\n=== 5-WAY STRATEGY COMPARISON (BLIND, B=30) ===", flush=True)
    for c in comp:
        print(
            f"  {c['strategy']:28s} | sites={c['sites_selected']} | cost={c['total_cost']} | "
            f"VoI={c['total_voi']:.4f} | ext_risk={c['total_extinction_risk_covered']:.2f} | "
            f"ghost_sites={c['total_ghost_sites_covered']}",
            flush=True,
        )

    print("\nPASS: Part 4 Ghost Population MILP optimizer verified.", flush=True)


if __name__ == "__main__":
    main()
