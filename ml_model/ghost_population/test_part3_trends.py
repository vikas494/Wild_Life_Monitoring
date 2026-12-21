"""
Part 3 Verification Test: Generative Royle-Link HMM + Trend Decomposition + VoI Scoring.
"""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_model.ghost_population.occupancy_model import run_occupancy_pipeline
from ml_model.ghost_population.trend_decomposition import run_trend_decomposition


def main() -> None:
    cdir = ROOT_DIR / "data" / "ghost_population" / "cleaned"
    print("[1/3] Running upgraded Generative Royle-Link occupancy pipeline...", flush=True)
    occ_res = run_occupancy_pipeline(cdir)
    dyn = occ_res["metrics"]["dynamic_hmm_calibrated"]
    assert dyn["roc_auc"] >= 0.965, f"AUC {dyn['roc_auc']} < 0.965"
    assert dyn["brier_score"] <= 0.075, f"Brier {dyn['brier_score']} > 0.075"

    print("[2/3] Running run_trend_decomposition()...", flush=True)
    tr_res = run_trend_decomposition(cdir)
    trends = tr_res["trends"]
    sites_p = tr_res["site_priorities"]
    summary = tr_res["summary"]

    print("[3/3] Asserting shapes, zero NaNs, and CAL extinction ROC-AUC >= 0.88...", flush=True)
    assert len(trends) == 1200
    assert len(sites_p) == 120
    assert trends["trend_category"].isna().sum() == 0
    assert sites_p["voi_score"].isna().sum() == 0

    ext_val = summary["cal_extinction_validation"]
    assert ext_val["extinction_roc_auc"] >= 0.88, f"Extinction AUC {ext_val['extinction_roc_auc']} < 0.88"

    print("\n=== TREND CATEGORY COUNTS (1,200 trajectories) ===", flush=True)
    print(json.dumps(summary["trend_category_counts"], indent=2), flush=True)

    print("\n=== CAL EXTINCTION VALIDATION ===", flush=True)
    print(json.dumps(ext_val, indent=2), flush=True)

    print("\n=== REGIONAL COUNTERFACTUAL ATTRIBUTION (CAL vs BLIND) ===", flush=True)
    for row in summary["regional_by_split"]:
        print(
            f"  {row['split']:5s} {row['region']:7s}: true_delta={row['true_ecological_delta']:+.4f} | "
            f"naive_delta={row['naive_observed_delta']:+.4f} | bias_gap={row['observation_bias_delta']:+.4f} | "
            f"ext={row['n_extinction']} ghost={row['n_ghost']} phantom={row['n_phantom']}",
            flush=True,
        )

    print("\n=== TOP 5 BLIND PRIORITY SITES ===", flush=True)
    for s in summary["top_10_blind_sites"][:5]:
        print(
            f"  {s['site_id']} ({s['region']}, cost={s['audit_cost']}): VoI={s['voi_score']:.4f}, "
            f"VoI/cost={s['voi_per_cost']:.4f}, ext={s['n_extinctions']}, ghost={s['n_ghosts']}, phantom={s['n_phantoms']}",
            flush=True,
        )

    print("\nPASS: Part 3 Ghost Population trend decomposition & VoI verified.", flush=True)


if __name__ == "__main__":
    main()
