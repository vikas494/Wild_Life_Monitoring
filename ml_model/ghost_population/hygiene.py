"""
Part 1: Offline Data Hygiene, Validation & CAL/BLIND Isolation Engine
for "The Ghost Population" dataset (100% offline, zero external API calls).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


WAVE_ORDER = ["W0", "W1", "W2", "W3"]


def _normalize_str_col(df: pd.DataFrame, col: str, mode: str) -> int:
    """Strip whitespace and normalize case ('upper' or 'lower'). Returns count of changed cells."""
    if col not in df.columns:
        return 0
    s = df[col]
    mask = s.notna()
    orig = s[mask].astype(str)
    normed = orig.str.strip().str.upper() if mode == "upper" else orig.str.strip().str.lower()
    changed = int((orig != normed).sum())
    df.loc[mask, col] = normed
    return changed


def _parse_reported_detection(series: pd.Series) -> Tuple[pd.Series, int]:
    """Parse '1'/'true'/1 -> 1.0, '0'/'false'/0 -> 0.0, else NaN. Returns (series, bool_str_count)."""
    bool_str_count = 0
    out = np.full(len(series), np.nan, dtype=np.float64)
    for idx, val in enumerate(series):
        if pd.isna(val):
            continue
        if isinstance(val, (bool, np.bool_)):
            out[idx] = 1.0 if val else 0.0
            continue
        if isinstance(val, (int, float, np.integer, np.floating)):
            if val == 1 or val == 1.0:
                out[idx] = 1.0
            elif val == 0 or val == 0.0:
                out[idx] = 0.0
            continue
        s = str(val).strip().lower()
        if s in {"true", "false"}:
            bool_str_count += 1
            out[idx] = 1.0 if s == "true" else 0.0
        elif s in {"1", "1.0"}:
            out[idx] = 1.0
        elif s in {"0", "0.0"}:
            out[idx] = 0.0
    return pd.Series(out, index=series.index, dtype="float64"), bool_str_count


def _parse_model_score(series: pd.Series) -> Tuple[pd.Series, int, int]:
    """
    Parse percentage strings ('19.93%' -> 0.1993) and floats,
    clip out-of-range (<0 or >1) to [0.0, 1.0].
    Returns (series, pct_parsed_count, clipped_count).
    """
    pct_count = 0
    clipped_count = 0
    out = np.full(len(series), np.nan, dtype=np.float64)
    for idx, val in enumerate(series):
        if pd.isna(val):
            continue
        s = str(val).strip()
        if not s or s.lower() == "nan":
            continue
        try:
            if s.endswith("%"):
                pct_count += 1
                num = float(s[:-1].strip()) / 100.0
            else:
                num = float(s)
        except ValueError:
            continue
        if num < 0.0 or num > 1.0:
            clipped_count += 1
            num = float(np.clip(num, 0.0, 1.0))
        out[idx] = num
    return pd.Series(out, index=series.index, dtype="float64"), pct_count, clipped_count


def _sanitize_unit_interval(df: pd.DataFrame, cols: List[str]) -> Dict[str, int]:
    """Set values <0.0 or >1.0 to NaN and return exact counts per column."""
    counts: Dict[str, int] = {}
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        bad = df[c].notna() & ((df[c] < 0.0) | (df[c] > 1.0))
        counts[c] = int(bad.sum())
        df.loc[bad, c] = np.nan
    return counts


def load_and_clean_campaign(data_dir: str | Path = "data/ghost_population") -> Dict[str, Any]:
    """
    Deterministic, auditable, 100% offline ingestion & cleaning pipeline for
    'The Ghost Population' campaign tables.
    """
    ddir = Path(data_dir)
    sites = pd.read_csv(ddir / "sites.csv")
    species = pd.read_csv(ddir / "species.csv")
    surveys = pd.read_csv(ddir / "surveys.csv")
    habitat = pd.read_csv(ddir / "habitat_by_wave.csv")
    detector = pd.read_csv(ddir / "detector_outputs.csv", low_memory=False)
    ref_occ = pd.read_csv(ddir / "reference_occupancy.csv")

    hygiene_report: Dict[str, Any] = {
        "raw_row_counts": {
            "sites": int(len(sites)),
            "species": int(len(species)),
            "surveys": int(len(surveys)),
            "habitat_by_wave": int(len(habitat)),
            "detector_outputs": int(len(detector)),
            "reference_occupancy": int(len(ref_occ)),
        },
        "normalization_fixes": {},
        "duplicates_removed": {},
        "type_and_range_sanitization": {},
        "imputation_counts": {},
    }

    # 1. String Normalization & Key Alignment
    norm_fixes: Dict[str, int] = {}
    for name, df, upper_cols, lower_cols in [
        ("sites", sites, ["site_id", "region"], []),
        ("species", species, ["species_id"], ["guild"]),
        ("surveys", surveys, ["survey_id", "site_id", "wave", "firmware"], ["modality", "time_of_day"]),
        ("habitat_by_wave", habitat, ["site_id", "wave"], []),
        ("detector_outputs", detector, ["survey_id", "species_id"], []),
        ("reference_occupancy", ref_occ, ["site_id", "species_id", "wave"], []),
    ]:
        total_fix = 0
        for c in upper_cols:
            total_fix += _normalize_str_col(df, c, "upper")
        for c in lower_cols:
            total_fix += _normalize_str_col(df, c, "lower")
        norm_fixes[name] = total_fix
    hygiene_report["normalization_fixes"] = norm_fixes

    # 2. Type Parsing & Domain-Range Sanitization (before coalescing so valid values win)
    det_parsed, bool_str_cnt = _parse_reported_detection(detector["reported_detection"])
    detector["reported_detection"] = det_parsed

    score_parsed, pct_cnt, score_clipped = _parse_model_score(detector["model_score"])
    detector["model_score"] = score_parsed

    detector["event_count"] = pd.to_numeric(detector["event_count"], errors="coerce")
    neg_events = detector["event_count"].notna() & (detector["event_count"] < 0)
    neg_event_cnt = int(neg_events.sum())
    detector.loc[neg_events, "event_count"] = np.nan

    surveys["scheduled_minutes"] = pd.to_numeric(surveys["scheduled_minutes"], errors="coerce")
    surveys["active_minutes"] = pd.to_numeric(surveys["active_minutes"], errors="coerce")
    neg_active = surveys["active_minutes"].notna() & (surveys["active_minutes"] < 0)
    neg_active_cnt = int(neg_active.sum())
    surveys.loc[neg_active, "active_minutes"] = np.nan

    over_sched = (
        surveys["active_minutes"].notna()
        & surveys["scheduled_minutes"].notna()
        & (surveys["active_minutes"] > surveys["scheduled_minutes"])
    )
    over_sched_cnt = int(over_sched.sum())
    surveys.loc[over_sched, "active_minutes"] = surveys.loc[over_sched, "scheduled_minutes"]

    survey_idx_sanitized = _sanitize_unit_interval(
        surveys, ["noise_index", "obstruction_index", "rain_index"]
    )
    hab_idx_sanitized = _sanitize_unit_interval(
        habitat, ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]
    )

    hygiene_report["type_and_range_sanitization"] = {
        "reported_detection_bool_strings": bool_str_cnt,
        "model_score_pct_strings": pct_cnt,
        "model_score_clipped": score_clipped,
        "negative_event_count_nulled": neg_event_cnt,
        "negative_active_minutes_nulled": neg_active_cnt,
        "active_minutes_capped_to_scheduled": over_sched_cnt,
        "surveys_out_of_range_nulled": survey_idx_sanitized,
        "habitat_out_of_range_nulled": hab_idx_sanitized,
    }

    # 3. Smart Deduplication (coalescing non-null in-range values)
    n_surv_raw = len(surveys)
    surveys = surveys.groupby("survey_id", as_index=False).first()
    hygiene_report["duplicates_removed"]["surveys"] = int(n_surv_raw - len(surveys))

    n_hab_raw = len(habitat)
    habitat = habitat.groupby(["site_id", "wave"], as_index=False).first()
    hygiene_report["duplicates_removed"]["habitat_by_wave"] = int(n_hab_raw - len(habitat))

    n_det_raw = len(detector)
    detector = detector.groupby(["survey_id", "species_id"], as_index=False).agg(
        reported_detection=("reported_detection", "max"),
        model_score=("model_score", "mean"),
        event_count=("event_count", "max"),
    )
    hygiene_report["duplicates_removed"]["detector_outputs"] = int(n_det_raw - len(detector))

    # 4. Strict CAL vs BLIND Split & Integrity Guards
    cal_site_ids = set(ref_occ["site_id"].unique())
    sites["split"] = np.where(sites["site_id"].isin(cal_site_ids), "CAL", "BLIND")

    orphan_det_surveys = set(detector["survey_id"]) - set(surveys["survey_id"])
    orphan_surv_sites = set(surveys["site_id"]) - set(sites["site_id"])
    orphan_hab_sites = set(habitat["site_id"]) - set(sites["site_id"])
    assert len(orphan_det_surveys) == 0, f"Orphan detector survey_ids: {len(orphan_det_surveys)}"
    assert len(orphan_surv_sites) == 0, f"Orphan survey site_ids: {len(orphan_surv_sites)}"
    assert len(orphan_hab_sites) == 0, f"Orphan habitat site_ids: {len(orphan_hab_sites)}"

    assert len(sites) == 120, f"Expected 120 sites, got {len(sites)}"
    assert int((sites["split"] == "CAL").sum()) == 60
    assert int((sites["split"] == "BLIND").sum()) == 60
    assert len(species) == 10, f"Expected 10 species, got {len(species)}"
    assert len(habitat) == 480, f"Expected 480 habitat rows, got {len(habitat)}"
    assert len(surveys) == 5760, f"Expected 5760 surveys, got {len(surveys)}"
    assert len(detector) <= 57600, f"Expected <=57600 detector rows, got {len(detector)}"

    # 5. Leakage-Free Imputation
    # 5a. Habitat: interpolate across W0->W1->W2->W3 within site_id, then (region, wave) median
    habitat = habitat.merge(sites[["site_id", "region", "initial_canopy"]], on="site_id", how="left")
    habitat["wave_num"] = habitat["wave"].map({w: i for i, w in enumerate(WAVE_ORDER)})
    habitat = habitat.sort_values(["site_id", "wave_num"]).reset_index(drop=True)

    hab_cols = ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]
    hab_imp_counts: Dict[str, int] = {}
    for col in hab_cols:
        was_na = habitat[col].isna()
        habitat[f"{col}_was_imputed"] = was_na
        hab_imp_counts[col] = int(was_na.sum())
        if col == "canopy_fraction":
            w0_na = (habitat["wave"] == "W0") & habitat[col].isna() & habitat["initial_canopy"].notna()
            habitat.loc[w0_na, col] = habitat.loc[w0_na, "initial_canopy"]
        habitat[col] = habitat.groupby("site_id")[col].transform(
            lambda s: s.interpolate(method="linear", limit_direction="both")
        )
        # Fallback to (region, wave) median
        rw_med = habitat.groupby(["region", "wave"])[col].transform("median")
        habitat[col] = habitat[col].fillna(rw_med).clip(0.0, 1.0)
    habitat = habitat.drop(columns=["initial_canopy", "wave_num"])

    # 5b. Surveys: impute NaN active_minutes (NEVER overwriting 0.0 outages!) and weather indices
    surveys = surveys.merge(sites[["site_id", "region"]], on="site_id", how="left")
    surv_imp_counts: Dict[str, int] = {}
    for col in ["active_minutes", "noise_index", "obstruction_index", "rain_index"]:
        was_na = surveys[col].isna()
        surveys[f"{col}_was_imputed"] = was_na
        surv_imp_counts[col] = int(was_na.sum())
        grp_med = surveys.groupby(["region", "wave", "modality"])[col].transform("median")
        fallback_med = surveys.groupby(["wave", "modality"])[col].transform("median")
        surveys[col] = surveys[col].fillna(grp_med).fillna(fallback_med)
        if col != "active_minutes":
            surveys[col] = surveys[col].clip(0.0, 1.0)

    surveys["is_sensor_outage"] = surveys["active_minutes"] == 0.0
    surveys["effort_fraction"] = (surveys["active_minutes"] / surveys["scheduled_minutes"]).clip(0.0, 1.0)

    hygiene_report["imputation_counts"] = {
        "habitat_by_wave": hab_imp_counts,
        "surveys": surv_imp_counts,
    }
    hygiene_report["clean_row_counts"] = {
        "sites": int(len(sites)),
        "cal_sites": int((sites["split"] == "CAL").sum()),
        "blind_sites": int((sites["split"] == "BLIND").sum()),
        "species": int(len(species)),
        "habitat_by_wave": int(len(habitat)),
        "surveys": int(len(surveys)),
        "detector_outputs": int(len(detector)),
        "reference_occupancy": int(len(ref_occ)),
        "sensor_outage_surveys": int(surveys["is_sensor_outage"].sum()),
    }
    hygiene_report["orphan_checks"] = {
        "orphan_detector_survey_ids": 0,
        "orphan_survey_site_ids": 0,
        "orphan_habitat_site_ids": 0,
    }

    # 6. Diagnostic Bias Summary
    bias_diagnostics = _compute_bias_diagnostics(sites, surveys, habitat, detector, ref_occ)

    return {
        "sites": sites,
        "species": species,
        "surveys": surveys,
        "habitat_by_wave": habitat,
        "detector_outputs": detector,
        "reference_occupancy": ref_occ,
        "hygiene_report": hygiene_report,
        "bias_diagnostics": bias_diagnostics,
    }


def _compute_bias_diagnostics(
    sites: pd.DataFrame,
    surveys: pd.DataFrame,
    habitat: pd.DataFrame,
    detector: pd.DataFrame,
    ref_occ: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute regional/wave sampling bias metrics and CAL firmware TPR/FPR."""
    surv_hab = surveys.merge(
        habitat[["site_id", "wave", "canopy_fraction", "disturbance_index"]],
        on=["site_id", "wave"],
        how="left",
    )
    surv_hab["is_f2"] = (surv_hab["firmware"] == "F2").astype(float)

    rw_summary = (
        surv_hab.groupby(["region", "wave"], as_index=False)
        .agg(
            mean_active_minutes=("active_minutes", "mean"),
            sensor_outage_rate=("is_sensor_outage", "mean"),
            f2_adoption_rate=("is_f2", "mean"),
            mean_noise_index=("noise_index", "mean"),
            mean_canopy_fraction=("canopy_fraction", "mean"),
            mean_disturbance_index=("disturbance_index", "mean"),
        )
        .sort_values(["region", "wave"])
    )

    # CAL-only ground truth comparison
    cal_det = (
        detector.merge(
            surveys[["survey_id", "site_id", "region", "wave", "firmware", "is_sensor_outage"]],
            on="survey_id",
            how="inner",
        )
        .merge(ref_occ, on=["site_id", "species_id", "wave"], how="inner")
    )
    cal_valid = cal_det[cal_det["reported_detection"].notna() & (~cal_det["is_sensor_outage"])].copy()

    cal_rw = (
        cal_valid.groupby(["region", "wave"], as_index=False)
        .agg(
            naive_detection_rate=("reported_detection", "mean"),
            true_occupancy_rate=("occupied", "mean"),
        )
        .sort_values(["region", "wave"])
    )

    fw_stats: List[Dict[str, Any]] = []
    for fw, grp in cal_valid.groupby("firmware"):
        pos = grp[grp["occupied"] == 1]
        neg = grp[grp["occupied"] == 0]
        tpr = float((pos["reported_detection"] == 1).mean()) if len(pos) else 0.0
        fpr = float((neg["reported_detection"] == 1).mean()) if len(neg) else 0.0
        fw_stats.append(
            {
                "firmware": fw,
                "n_observations": int(len(grp)),
                "tpr": round(tpr, 4),
                "fpr": round(fpr, 4),
            }
        )

    return {
        "by_region_wave": rw_summary.round(4).to_dict(orient="records"),
        "cal_naive_vs_true": cal_rw.round(4).to_dict(orient="records"),
        "cal_firmware_performance": fw_stats,
    }


def save_clean_cache(
    result: Dict[str, Any],
    cache_dir: str | Path = "data/ghost_population/cleaned",
) -> Path:
    """Persist cleaned parquet tables + JSON reports locally for <0.2s offline loading."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    for tbl in ("sites", "species", "surveys", "habitat_by_wave", "detector_outputs", "reference_occupancy"):
        result[tbl].to_parquet(cdir / f"{tbl}.parquet", index=False)
    with open(cdir / "hygiene_report.json", "w", encoding="utf-8") as f:
        json.dump(result["hygiene_report"], f, indent=2)
    with open(cdir / "bias_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(result["bias_diagnostics"], f, indent=2)
    return cdir
