"""
Part 1 Verification Test: Offline Data Hygiene, Validation & CAL/BLIND Isolation.
"""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_model.ghost_population.hygiene import load_and_clean_campaign, save_clean_cache


def main() -> None:
    print("[1/4] Running load_and_clean_campaign('data/ghost_population')...", flush=True)
    res = load_and_clean_campaign(ROOT_DIR / "data" / "ghost_population")

    sites = res["sites"]
    species = res["species"]
    habitat = res["habitat_by_wave"]
    surveys = res["surveys"]
    detector = res["detector_outputs"]
    hr = res["hygiene_report"]
    bd = res["bias_diagnostics"]

    print("[2/4] Asserting shapes & zero orphan joins...", flush=True)
    assert len(sites) == 120
    assert int((sites["split"] == "CAL").sum()) == 60
    assert int((sites["split"] == "BLIND").sum()) == 60
    assert len(species) == 10
    assert len(habitat) == 480
    assert len(surveys) == 5760
    assert len(detector) <= 57600
    assert len(set(detector["survey_id"]) - set(surveys["survey_id"])) == 0
    assert len(set(surveys["site_id"]) - set(sites["site_id"])) == 0

    print("[3/4] Asserting zero out-of-range or negative corrupt values...", flush=True)
    for col in ("noise_index", "obstruction_index", "rain_index"):
        s = surveys[col].dropna()
        assert (s >= 0.0).all() and (s <= 1.0).all(), f"Out of range in surveys.{col}"
    for col in ("canopy_fraction", "fragmentation", "disturbance_index", "water_availability"):
        s = habitat[col].dropna()
        assert (s >= 0.0).all() and (s <= 1.0).all(), f"Out of range in habitat.{col}"

    ms = detector["model_score"].dropna()
    assert (ms >= 0.0).all() and (ms <= 1.0).all()
    ec = detector["event_count"].dropna()
    assert (ec >= 0.0).all()
    am = surveys["active_minutes"].dropna()
    assert (am >= 0.0).all()

    print("[4/4] Saving clean parquet cache...", flush=True)
    cdir = save_clean_cache(res, ROOT_DIR / "data" / "ghost_population" / "cleaned")
    assert (cdir / "surveys.parquet").exists()
    assert (cdir / "hygiene_report.json").exists()

    print("\n=== HYGIENE REPORT ===", flush=True)
    print(json.dumps(hr, indent=2), flush=True)
    print("\n=== BIAS DIAGNOSTICS (CAL Firmware TPR/FPR) ===", flush=True)
    print(json.dumps(bd["cal_firmware_performance"], indent=2), flush=True)
    print("\n=== BIAS DIAGNOSTICS (CAL Naive vs True Occupancy) ===", flush=True)
    print(json.dumps(bd["cal_naive_vs_true"], indent=2), flush=True)
    print("\nPASS: Part 1 Ghost Population hygiene verified.", flush=True)


if __name__ == "__main__":
    main()
