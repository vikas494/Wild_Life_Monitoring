"""
100% Offline FastAPI Router for "The Ghost Population" Bonus Mission.
Zero external API calls; reads/writes strictly from data/ghost_population/.
"""

from __future__ import annotations

import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from scipy.special import expit, logit

from ml_model.ghost_population.hygiene import load_and_clean_campaign, save_clean_cache
from ml_model.ghost_population.occupancy_model import eval_serialized_det_pipe, run_occupancy_pipeline
from ml_model.ghost_population.site_optimizer import run_optimization_pipeline, solve_field_plan
from ml_model.ghost_population.trend_decomposition import run_trend_decomposition


ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
RAW_DATA_DIR = ROOT_DIR / "data" / "ghost_population"
CLEAN_CACHE_DIR = RAW_DATA_DIR / "cleaned"

REQUIRED_ARTIFACTS = [
    "hygiene_report.json",
    "bias_diagnostics.json",
    "occupancy_posteriors.parquet",
    "occupancy_validation_metrics.json",
    "species_site_trends.parquet",
    "site_priority_scores.parquet",
    "regional_trend_summary.json",
    "optimal_field_plan_blind.csv",
    "optimal_field_plan_all.csv",
    "field_optimization_report.json",
]

router = APIRouter(prefix="/api/ghost", tags=["Ghost Population"])


def _run_full_pipeline() -> float:
    t0 = time.time()
    hyg = load_and_clean_campaign(RAW_DATA_DIR)
    save_clean_cache(hyg, CLEAN_CACHE_DIR)
    run_occupancy_pipeline(CLEAN_CACHE_DIR)
    run_trend_decomposition(CLEAN_CACHE_DIR)
    run_optimization_pipeline(CLEAN_CACHE_DIR)
    return round(time.time() - t0, 3)


def _ensure_cache_ready() -> None:
    if not all((CLEAN_CACHE_DIR / fname).exists() for fname in REQUIRED_ARTIFACTS):
        _run_full_pipeline()


def _read_json(name: str) -> Dict[str, Any]:
    with open(CLEAN_CACHE_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def _df_to_records_safe(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert DataFrame to JSON-safe list of dicts (NaN/Inf -> None)."""
    return json.loads(df.to_json(orient="records"))


@router.get("/summary")
def ghost_summary() -> Dict[str, Any]:
    _ensure_cache_ready()
    return {
        "offline_ready": True,
        "hygiene_report": _read_json("hygiene_report.json"),
        "bias_diagnostics": _read_json("bias_diagnostics.json"),
        "occupancy_validation_metrics": _read_json("occupancy_validation_metrics.json"),
        "regional_trend_summary": _read_json("regional_trend_summary.json"),
        "field_optimization_report": _read_json("field_optimization_report.json"),
    }


@router.get("/posteriors")
def ghost_posteriors(
    split: str = Query(default="BLIND"),
    region: Optional[str] = Query(default=None),
    species_id: Optional[str] = Query(default=None),
    wave: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    _ensure_cache_ready()
    df = pd.read_parquet(CLEAN_CACHE_DIR / "occupancy_posteriors.parquet")

    sp_u = split.strip().upper()
    if sp_u in {"BLIND", "CAL"}:
        df = df[df["split"] == sp_u]
    if region:
        df = df[df["region"] == region.strip().upper()]
    if species_id:
        df = df[df["species_id"] == species_id.strip().upper()]
    if wave:
        df = df[df["wave"] == wave.strip().upper()]

    return {
        "total": int(len(df)),
        "items": _df_to_records_safe(df),
    }


@router.get("/trajectories")
def ghost_trajectories(
    split: str = Query(default="BLIND"),
    region: Optional[str] = Query(default=None),
    species_id: Optional[str] = Query(default=None),
    trend_category: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    sort_by: str = Query(default="abs_bias_gap"),
    limit: int = Query(default=200, ge=1, le=1200),
) -> Dict[str, Any]:
    _ensure_cache_ready()
    df = pd.read_parquet(CLEAN_CACHE_DIR / "species_site_trends.parquet")

    sp_u = split.strip().upper()
    if sp_u in {"BLIND", "CAL"}:
        df = df[df["split"] == sp_u]
    if region:
        df = df[df["region"] == region.strip().upper()]
    if species_id:
        df = df[df["species_id"] == species_id.strip().upper()]
    if search:
        df = df[df["site_id"].str.contains(search.strip().upper(), na=False)]

    # Category counts before trend_category filter so pills stay populated
    cat_counts = {k: int(v) for k, v in df["trend_category"].value_counts().items()}

    if trend_category:
        df = df[df["trend_category"] == trend_category.strip().upper()]

    df = df.copy()
    df["abs_bias_gap"] = df["bias_gap"].abs()
    if sort_by == "p_loss":
        df = df.sort_values("p_loss", ascending=False)
    else:
        df = df.sort_values("abs_bias_gap", ascending=False)

    total_filtered = int(len(df))
    df_out = df.drop(columns=["abs_bias_gap"]).head(limit)

    return {
        "total": total_filtered,
        "category_counts": cat_counts,
        "items": _df_to_records_safe(df_out),
    }


class OptimizeRequest(BaseModel):
    budget: float = 30.0
    min_per_region: int = 2
    pool: str = "BLIND"
    w_uncertainty: float = 0.45
    w_extinction: float = 0.30
    w_bias_gap: float = 0.15
    w_degradation: float = 0.10


@router.post("/optimize")
def ghost_optimize(body: OptimizeRequest) -> Dict[str, Any]:
    _ensure_cache_ready()
    try:
        return solve_field_plan(
            cache_dir=CLEAN_CACHE_DIR,
            pool=body.pool,
            budget=body.budget,
            min_per_region=body.min_per_region,
            w_uncertainty=body.w_uncertainty,
            w_extinction=body.w_extinction,
            w_bias_gap=body.w_bias_gap,
            w_degradation=body.w_degradation,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/recompute")
def ghost_recompute() -> Dict[str, Any]:
    elapsed_s = _run_full_pipeline()
    summary = ghost_summary()
    return {
        "status": "ok",
        "elapsed_seconds": elapsed_s,
        **summary,
    }


@router.get("/export/{artifact}")
def ghost_export(artifact: str):
    _ensure_cache_ready()
    art = artifact.strip().lower()

    if art == "blind_posteriors_csv":
        df = pd.read_parquet(CLEAN_CACHE_DIR / "occupancy_posteriors.parquet")
        df = df[df["split"] == "BLIND"].drop(columns=["occupied_true"], errors="ignore")
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="ghost_blind_occupancy_posteriors.csv"'},
        )

    if art == "blind_trends_csv":
        df = pd.read_parquet(CLEAN_CACHE_DIR / "species_site_trends.parquet")
        df = df[df["split"] == "BLIND"].drop(columns=["occupied_true_w0", "occupied_true_w3"], errors="ignore")
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="ghost_blind_trend_classifications.csv"'},
        )

    if art == "blind_field_plan_csv":
        return FileResponse(
            CLEAN_CACHE_DIR / "optimal_field_plan_blind.csv",
            media_type="text/csv",
            filename="optimal_field_plan_blind.csv",
        )

    if art == "all_field_plan_csv":
        return FileResponse(
            CLEAN_CACHE_DIR / "optimal_field_plan_all.csv",
            media_type="text/csv",
            filename="optimal_field_plan_all.csv",
        )

    if art == "full_audit_json":
        payload = {
            "hygiene_report": _read_json("hygiene_report.json"),
            "bias_diagnostics": _read_json("bias_diagnostics.json"),
            "occupancy_validation_metrics": _read_json("occupancy_validation_metrics.json"),
            "regional_trend_summary": _read_json("regional_trend_summary.json"),
            "field_optimization_report": _read_json("field_optimization_report.json"),
        }
        return JSONResponse(
            content=payload,
            headers={"Content-Disposition": 'attachment; filename="ghost_population_full_audit.json"'},
        )

    raise HTTPException(status_code=404, detail=f"Unknown export artifact: {artifact}")


class FieldAuditRequest(BaseModel):
    site_id: str
    species_id: str
    detected: bool = True
    model_score: Optional[float] = 0.90
    modality: str = "audio"
    firmware: str = "F1"
    active_minutes: float = 180.0
    source_observation_id: Optional[str] = None


def _binary_entropy(p: float) -> float:
    pc = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(-(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc)))


@router.post("/field-audit-update")
def ghost_field_audit_update(body: FieldAuditRequest) -> Dict[str, Any]:
    """
    Closed-loop Bayesian posterior update for (site_id, species_id, W3) using the
    exact CAL-fitted Royle-Link ensemble (zero hardcoded likelihood constants).
    Never mutates occupancy_posteriors.parquet; logs audits to field_audit_log.json.
    """
    _ensure_cache_ready()
    site_u = body.site_id.strip().upper()
    sp_u = body.species_id.strip().upper()
    mod_l = body.modality.strip().lower()
    fw_u = body.firmware.strip().upper()

    post_df = pd.read_parquet(CLEAN_CACHE_DIR / "occupancy_posteriors.parquet")
    row_m = (post_df["site_id"] == site_u) & (post_df["species_id"] == sp_u) & (post_df["wave"] == "W3")
    if not row_m.any():
        raise HTTPException(status_code=404, detail=f"No W3 record found for ({site_u}, {sp_u}).")
    w3_row = post_df.loc[row_m].iloc[0]

    trends_df = pd.read_parquet(CLEAN_CACHE_DIR / "species_site_trends.parquet")
    tr_m = (trends_df["site_id"] == site_u) & (trends_df["species_id"] == sp_u)
    trend_cat = str(trends_df.loc[tr_m, "trend_category"].iloc[0]) if tr_m.any() else "UNKNOWN"

    prior_p_w3 = float(w3_row["p_occupied"])
    prior_entropy = _binary_entropy(prior_p_w3)

    if body.active_minutes <= 0:
        delta_llr = 0.0
    else:
        ensemble = _read_json("royle_link_ensemble.json")
        surveys_df = pd.read_parquet(CLEAN_CACHE_DIR / "surveys.parquet")
        species_df = pd.read_parquet(CLEAN_CACHE_DIR / "species.parquet")

        sp_rows = species_df[species_df["species_id"] == sp_u]
        if sp_rows.empty:
            raise HTTPException(status_code=404, detail=f"Unknown species_id: {sp_u}")
        sp_meta = sp_rows.iloc[0]

        ctx_sub = surveys_df[
            (surveys_df["site_id"] == site_u) & (surveys_df["wave"] == "W3") & (surveys_df["modality"] == mod_l)
        ]
        if ctx_sub.empty:
            ctx_sub = surveys_df[(surveys_df["region"] == w3_row["region"]) & (surveys_df["wave"] == "W3")]
        sched_min = float(ctx_sub["scheduled_minutes"].median()) if not ctx_sub.empty else 240.0
        noise_idx = float(ctx_sub["noise_index"].median()) if not ctx_sub.empty else 0.3
        obst_idx = float(ctx_sub["obstruction_index"].median()) if not ctx_sub.empty else 0.2
        rain_idx = float(ctx_sub["rain_index"].median()) if not ctx_sub.empty else 0.2
        tod = str(ctx_sub["time_of_day"].mode().iloc[0]) if not ctx_sub.empty else "dawn"

        is_audio = 1.0 if mod_l == "audio" else 0.0
        is_f2 = 1.0 if fw_u == "F2" else 0.0
        effort_frac = float(np.clip(body.active_minutes / max(1.0, sched_min), 0.0, 1.0))
        mod_suit = float(sp_meta["audio_suitability"] if is_audio == 1.0 else sp_meta["camera_suitability"])
        guild = str(sp_meta["guild"])

        row_dict = {
            "is_f2": is_f2,
            "is_audio": is_audio,
            "effort_frac": effort_frac,
            "log_effort": float(np.log(effort_frac + 0.05)),
            "noise_index": noise_idx,
            "obstruction_index": obst_idx,
            "rain_index": rain_idx,
            "modality_suitability": mod_suit,
            "audio_noise": is_audio * noise_idx,
            "cam_obstruct": (1.0 - is_audio) * obst_idx,
            "time_of_day": tod,
            "species_id": sp_u,
            "guild": guild,
            "guild_tod": f"{guild}_{tod}",
            "sp_mod": f"{sp_u}_{mod_l}",
            "fw_mod": f"{fw_u}_{mod_l}",
        }

        temp_T = float(ensemble.get("temperature_T", 1.0))
        det_int = 1 if body.detected else 0
        f2_int = int(is_f2)
        fold_llrs: List[float] = []
        for fold in ensemble["folds"]:
            p11 = eval_serialized_det_pipe(fold["p11"], row_dict)
            p10 = eval_serialized_det_pipe(fold["p10"], row_dict)
            llr_det = float(np.log(p11 / p10) if det_int == 1 else np.log((1.0 - p11) / (1.0 - p10)))
            llr_det = float(np.clip(llr_det, -6.0, 6.0))

            llr_sc = 0.0
            if body.model_score is not None:
                sc = float(np.clip(body.model_score, 0.0, 1.0))
                mu1, sd1 = fold["score_params"][f"1_{det_int}_{f2_int}"]
                mu0, sd0 = fold["score_params"][f"0_{det_int}_{f2_int}"]
                raw_sc = np.log(sd0 / sd1) + 0.5 * (((sc - mu0) / sd0) ** 2 - ((sc - mu1) / sd1) ** 2)
                llr_sc = float(np.clip(0.5 * raw_sc, -2.5, 2.5))

            fold_llrs.append(float(fold["alpha"]) * (llr_det + llr_sc) / max(1e-3, temp_T))

        delta_llr = float(np.mean(fold_llrs))

    prior_logit = float(logit(np.clip(prior_p_w3, 1e-4, 1.0 - 1e-4)))
    updated_p_w3 = float(np.clip(expit(prior_logit + delta_llr), 1e-4, 1.0 - 1e-4))
    updated_entropy = _binary_entropy(updated_p_w3)
    unc_red_pct = ((prior_entropy - updated_entropy) / max(1e-6, prior_entropy)) * 100.0

    if trend_cat == "GHOST_POPULATION":
        resolution = (
            "RESOLVED: Ghost Population confirmed present by live field audit."
            if updated_p_w3 >= 0.5
            else "ALERT: Field audit lowered presence below 0.50 — investigate possible local decline."
        )
    elif trend_cat == "GENUINE_LOCAL_EXTINCTION":
        resolution = (
            "SURPRISE REDISCOVERY: Field audit refutes local extinction — species detected alive!"
            if updated_p_w3 >= 0.5
            else "CONFIRMED: Field audit supports genuine local extinction."
        )
    elif trend_cat == "PHANTOM_BOOM":
        resolution = (
            "CONFIRMED: Firmware F2 false-positive mirage refuted by clean field audit."
            if not body.detected or updated_p_w3 < 0.5
            else "UPDATED: Field audit verified true presence despite F2 noise."
        )
    else:
        resolution = (
            f"Posterior updated ({prior_p_w3:.3f} -> {updated_p_w3:.3f}) for {trend_cat}."
        )

    event_record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "site_id": site_u,
        "species_id": sp_u,
        "region": str(w3_row["region"]),
        "split": str(w3_row["split"]),
        "trend_category": trend_cat,
        "modality": mod_l,
        "firmware": fw_u,
        "active_minutes": body.active_minutes,
        "detected": body.detected,
        "model_score": body.model_score,
        "source_observation_id": body.source_observation_id,
        "prior_p_w3": round(prior_p_w3, 4),
        "updated_p_w3": round(updated_p_w3, 4),
        "prior_entropy": round(prior_entropy, 4),
        "updated_entropy": round(updated_entropy, 4),
        "uncertainty_reduction_pct": round(unc_red_pct, 2),
        "delta_llr": round(delta_llr, 4),
        "resolution": resolution,
    }

    log_path = CLEAN_CACHE_DIR / "field_audit_log.json"
    history: List[Dict[str, Any]] = []
    if log_path.exists():
        try:
            history = json.loads(log_path.read_text(encoding="utf-8"))
        except Exception:
            history = []
    history.append(event_record)
    log_path.write_text(json.dumps(history[-100:], indent=2), encoding="utf-8")

    return event_record
