"""
Part 2 Verification Test: Dynamic False-Positive-Aware HMM Occupancy & Uncertainty.
"""

import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_model.ghost_population.occupancy_model import run_occupancy_pipeline


def main() -> None:
    t0 = time.time()
    print("[1/3] Running run_occupancy_pipeline()...", flush=True)
    res = run_occupancy_pipeline(ROOT_DIR / "data" / "ghost_population" / "cleaned")
    elapsed = time.time() - t0
    df = res["posteriors"]
    m = res["metrics"]

    print(f"[2/3] Completed in {elapsed:.2f}s. Checking output shapes & invariants...", flush=True)
    assert elapsed < 15.0, f"Too slow: {elapsed:.2f}s"
    assert len(df) == 4800, f"Expected 4800 rows, got {len(df)}"
    assert int((df["split"] == "CAL").sum()) == 2400
    assert int((df["split"] == "BLIND").sum()) == 2400
    assert df["p_occupied"].isna().sum() == 0
    assert (df["p_occupied"] > 0.0).all() and (df["p_occupied"] < 1.0).all()
    assert df.loc[df["split"] == "BLIND", "occupied_true"].isna().all()

    dyn = m["dynamic_hmm_calibrated"]
    print(f"[3/3] Checking CAL OOF targets: AUC={dyn['roc_auc']}, Brier={dyn['brier_score']}, LogLoss={dyn['log_loss']}, ECE={dyn['ece']}", flush=True)
    assert dyn["roc_auc"] >= 0.975, f"AUC {dyn['roc_auc']} < 0.975"
    assert dyn["brier_score"] <= 0.062, f"Brier {dyn['brier_score']} > 0.062"
    assert dyn["log_loss"] <= 0.20, f"LogLoss {dyn['log_loss']} > 0.20"
    assert dyn["ece"] <= 0.03, f"ECE {dyn['ece']} > 0.03"

    print("\n=== BENCHMARK COMPARISON (CAL 60 sites, strict OOF) ===", flush=True)
    print(
        json.dumps(
            {
                "naive_baseline": m["naive_baseline"],
                "static_bayes": m["static_bayes"],
                "dynamic_hmm_calibrated": m["dynamic_hmm_calibrated"],
                "markov_parameters": m["markov_parameters"],
            },
            indent=2,
        ),
        flush=True,
    )

    print("\n=== REGIONAL W0->W3 TRENDS (CAL) ===", flush=True)
    for row in m["regional_trends"]["CAL"]:
        print(f"  {row['region']:7s} {row['wave']}: naive={row['naive_rate']:.4f} | model={row['model_predicted']:.4f} | true={row['true_occupancy']:.4f}", flush=True)

    print("\n=== REGIONAL W0->W3 TRENDS (BLIND) ===", flush=True)
    for row in m["regional_trends"]["BLIND"]:
        print(f"  {row['region']:7s} {row['wave']}: naive={row['naive_rate']:.4f} | model={row['model_predicted']:.4f}", flush=True)

    print("\nPASS: Part 2 Ghost Population occupancy model verified.", flush=True)


if __name__ == "__main__":
    main()
