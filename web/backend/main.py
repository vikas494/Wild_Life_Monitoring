"""
Beyond the Canopy — FastAPI Backend (web/backend/main.py)
Imports ml_model directly in one process to keep RAM safe on a 12 GB machine.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import desc
from sqlalchemy.orm import Session

# Load web/backend/.env before importing db
BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(BACKEND_DIR / ".env")

ROOT_DIR = BACKEND_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_model.clustering import cluster_research_embeddings
from ml_model.continual_learning import register_new_species
from ml_model.embedders import MultimodalEmbedder
from ml_model.predictor import BUNDLE_DIR, BeyondTheCanopyPredictor
from ml_model.preprocessing import (
    compute_image_phash,
    compute_sha256,
    generate_spectrograms,
    phash_distance,
    preprocess_audio,
    preprocess_image,
)
from ml_model.xai import build_xai_payload, generate_patch_occlusion_saliency

from db import (
    DB_BACKEND,
    DataStoreEntry,
    ModelAuditRun,
    Observation,
    Prediction,
    RegisteredSpecies,
    ResearchStoreEntry,
    UnknownCluster,
    get_db,
    init_db,
    seed_model_audit,
)
from services.adaption_service import (
    export_hitl_jsonl,
    generate_ecological_report,
    get_adaption_config,
    upload_hitl_jsonl,
)
from services.ecological_service import check_ecological_plausibility
from routers.ghost_population import router as ghost_router


UPLOADS_DIR = BACKEND_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR = BACKEND_DIR / "exports"
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Beyond the Canopy API", version="1.0.0")

frontend_origin = os.getenv("FRONTEND_ORIGIN", "http://localhost:5173")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_origin, "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(ghost_router)

# Lazy singletons
_predictor: Optional[BeyondTheCanopyPredictor] = None
_embedder: Optional[MultimodalEmbedder] = None


def get_predictor() -> BeyondTheCanopyPredictor:
    global _predictor
    if _predictor is None:
        _predictor = BeyondTheCanopyPredictor(BUNDLE_DIR)
    return _predictor


def get_embedder() -> MultimodalEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = MultimodalEmbedder(BUNDLE_DIR / "model_config.json", keep_both=False)
    return _embedder


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    # Load lightweight MLP fusion bundle (~few MB) at startup
    get_predictor()


def _media_url(abs_path: Optional[str]) -> Optional[str]:
    if not abs_path:
        return None
    try:
        rel = Path(abs_path).resolve().relative_to(UPLOADS_DIR.resolve())
        return f"/api/media/{rel.as_posix()}"
    except Exception:
        return None


def _serialize_observation_bundle(
    obs: Observation,
    pred: Optional[Prediction],
    data_entry: Optional[DataStoreEntry] = None,
    research_entry: Optional[ResearchStoreEntry] = None,
) -> Dict[str, Any]:
    adaption_cfg = get_adaption_config()
    obs_dict = {
        "id": obs.id,
        "created_at": obs.created_at.isoformat() if obs.created_at else None,
        "title": obs.title,
        "audio_url": _media_url(obs.audio_path),
        "image_url": _media_url(obs.image_path),
        "raw_spectrogram_url": _media_url(obs.raw_spectrogram_path),
        "denoised_spectrogram_url": _media_url(obs.denoised_spectrogram_path),
        "enhanced_image_url": _media_url(obs.enhanced_image_path),
        "saliency_image_url": _media_url(obs.saliency_image_path),
        "file_sha256": obs.file_sha256,
        "image_phash": obs.image_phash,
        "country": obs.country,
        "lat": obs.lat,
        "lon": obs.lon,
        "season": obs.season,
        "time_of_day": obs.time_of_day,
        "has_geo": obs.has_geo,
        "has_time": obs.has_time,
        "has_audio": obs.has_audio,
        "has_image": obs.has_image,
        "audio_quality_score": obs.audio_quality_score,
        "image_quality_score": obs.image_quality_score,
        "is_duplicate": obs.is_duplicate,
        "label_status": obs.label_status,
    }
    pred_dict = None
    if pred is not None:
        pred_dict = {
            "id": pred.id,
            "observation_id": pred.observation_id,
            "category": pred.category,
            "is_noise": pred.is_noise,
            "top_predictions": pred.top_predictions,
            "window_detections": pred.window_detections,
            "bio_signal_prob": pred.bio_signal_prob,
            "confidence": pred.confidence,
            "entropy": pred.entropy,
            "mahalanobis_distance": pred.mahalanobis_distance,
            "energy_score": pred.energy_score,
            "modality_weights": pred.modality_weights,
            "cross_modal_conflict": pred.cross_modal_conflict,
            "ecological_plausibility": pred.ecological_plausibility,
            "investigation_priority": pred.investigation_priority,
            "xai_payload": pred.xai_payload,
            "adaption_report": pred.adaption_report,
            "created_at": pred.created_at.isoformat() if pred.created_at else None,
        }
    hitl_status = None
    if data_entry is not None:
        hitl_status = {
            "store": "data_store",
            "verdict": data_entry.human_verdict,
            "final_species_label": data_entry.final_species_label,
            "notes": data_entry.reviewer_notes,
        }
    elif research_entry is not None:
        hitl_status = {
            "store": "research_store",
            "verdict": "not_possible",
            "status": research_entry.status,
            "cluster_id": research_entry.cluster_id,
            "notes": research_entry.notes,
        }

    return {
        "observation": obs_dict,
        "prediction": pred_dict,
        "hitl": hitl_status,
        "adaption_chat_url": adaption_cfg["chat_url"],
    }


@app.get("/api/health")
def health_check(db: Session = Depends(get_db)) -> Dict[str, Any]:
    pred = get_predictor()
    adaption_cfg = get_adaption_config()
    db_ok = True
    try:
        db.query(ModelAuditRun).first()
    except Exception:
        db_ok = False

    return {
        "status": "ok" if db_ok else "degraded",
        "db_connected": db_ok,
        "db_backend": DB_BACKEND,
        "ml_bundle_loaded": pred is not None,
        "adaption_configured": adaption_cfg["configured"],
        "adaption_chat_url": adaption_cfg["chat_url"],
        "device": pred.device,
        "active_class_count": pred.num_classes,
    }


@app.get("/api/model-info")
def model_info(db: Session = Depends(get_db)) -> Dict[str, Any]:
    with open(BUNDLE_DIR / "model_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(BUNDLE_DIR / "data_quality_report.json", "r", encoding="utf-8") as f:
        dqr = json.load(f)
    runs = []
    try:
        runs = db.query(ModelAuditRun).order_by(desc(ModelAuditRun.created_at)).all()
    except Exception:
        runs = []
    mods = ", ".join(cfg.get("modalities_trained", ["audio", "image"]))
    counts = cfg.get("training_counts", {})
    counts_str = ", ".join(f"{k}: {v}" for k, v in counts.items()) if counts else "N/A"
    return {
        "model_config": cfg,
        "data_quality_report": dqr,
        "training_modality_note": (
            f"Bundle {cfg.get('version', 'v2')} trained on modalities [{mods}] "
            f"({counts_str}). Clean rows: {dqr.get('final_clean_rows', '—')} "
            f"(null_geo_masked={dqr.get('null_geo_masked', '—')}, "
            f"null_time_masked={dqr.get('null_time_masked', '—')})."
        ),
        "audit_runs": [
            {
                "id": r.id,
                "run_name": r.run_name,
                "metrics": r.metrics,
                "data_quality_report": r.data_quality_report,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in runs
        ],
    }


@app.get("/api/media/{subpath:path}")
def serve_media(subpath: str):
    target = (UPLOADS_DIR / subpath).resolve()
    if not str(target).startswith(str(UPLOADS_DIR.resolve())) or not target.is_file():
        raise HTTPException(status_code=404, detail="Media file not found")
    return FileResponse(target)


def _run_analysis_pipeline(
    db: Session,
    audio_file_path: Optional[Path],
    image_file_path: Optional[Path],
    obs_id: str,
    obs_dir: Path,
    title: Optional[str],
    country: Optional[str],
    lat: Optional[float],
    lon: Optional[float],
    season: Optional[str],
    time_of_day: Optional[str],
) -> Dict[str, Any]:
    predictor = get_predictor()
    embedder = get_embedder()

    sha_parts: List[str] = []
    phash_val: Optional[str] = None
    is_dup = False

    audio_embeddings: Optional[List[Dict[str, Any]]] = None
    audio_metrics: Optional[Dict[str, Any]] = None
    audio_spec_summary: Optional[Dict[str, Any]] = None
    raw_spec_path: Optional[Path] = None
    den_spec_path: Optional[Path] = None

    if audio_file_path is not None:
        a_sha = compute_sha256(audio_file_path)
        sha_parts.append(a_sha)
        if db.query(Observation).filter(Observation.file_sha256.contains(a_sha)).first():
            is_dup = True

        a_prep = preprocess_audio(audio_file_path)
        audio_metrics = a_prep["metrics"]
        raw_spec_path = obs_dir / "raw_spectrogram.png"
        den_spec_path = obs_dir / "denoised_spectrogram.png"
        audio_spec_summary = generate_spectrograms(
            a_prep["y_raw"],
            a_prep["y_denoised"],
            a_prep["sr"],
            raw_spec_path,
            den_spec_path,
        )
        audio_embeddings = []
        for win in a_prep["windows"]:
            emb = embedder.embed_audio(win["samples"], sr=a_prep["sr"])
            audio_embeddings.append(
                {
                    "window_index": win["window_index"],
                    "start_sec": win["start_sec"],
                    "end_sec": win["end_sec"],
                    "embedding": emb,
                }
            )

    img_emb = None
    img_metrics: Optional[Dict[str, Any]] = None
    enh_img_path: Optional[Path] = None
    sal_img_path: Optional[Path] = None
    saliency_summary: Optional[Dict[str, Any]] = None
    pil_enhanced = None

    if image_file_path is not None:
        i_sha = compute_sha256(image_file_path)
        sha_parts.append(i_sha)
        phash_val = compute_image_phash(image_file_path)
        if db.query(Observation).filter(Observation.file_sha256.contains(i_sha)).first():
            is_dup = True
        elif phash_val:
            existing_phashes = db.query(Observation.image_phash).filter(Observation.image_phash.isnot(None)).all()
            for (ex_p,) in existing_phashes:
                if ex_p and phash_distance(phash_val, ex_p) <= 4:
                    is_dup = True
                    break

        enh_img_path = obs_dir / "enhanced_image.png"
        i_prep = preprocess_image(image_file_path, enhanced_out_path=enh_img_path)
        img_metrics = i_prep["metrics"]
        pil_enhanced = i_prep["pil_enhanced"]
        img_emb = embedder.embed_image(pil_enhanced)

    qual_vals = [
        m["quality_score"] for m in (audio_metrics, img_metrics) if m is not None and "quality_score" in m
    ]
    combined_quality = float(sum(qual_vals) / len(qual_vals)) if qual_vals else 0.7

    pred_out = predictor.predict(
        audio_embeddings=audio_embeddings,
        image_embedding=img_emb,
        season=season,
        time_of_day=time_of_day,
        lat=lat,
        lon=lon,
        quality_score=combined_quality,
    )

    if pil_enhanced is not None and img_emb is not None:
        sal_img_path = obs_dir / "saliency_overlay.png"
        top_cid = pred_out["top_predictions"][0]["class_id"]
        saliency_summary = generate_patch_occlusion_saliency(
            pil_enhanced=pil_enhanced,
            embedder=embedder,
            predictor=predictor,
            base_img_emb=img_emb,
            target_class_idx=top_cid,
            out_path=sal_img_path,
        )

    # Free heavy backbone RAM after inference
    embedder.unload_all()

    xai_payload = build_xai_payload(
        prediction=pred_out,
        audio_spec_summary=audio_spec_summary,
        audio_metrics=audio_metrics,
        image_metrics=img_metrics,
        saliency_summary=saliency_summary,
    )

    has_geo = pred_out["context_prior_delta"]["has_geo"]
    has_time = pred_out["context_prior_delta"]["has_time"]
    top_pred0 = pred_out["top_predictions"][0] if pred_out["top_predictions"] else {}
    top_species = top_pred0.get("scientific_name") or top_pred0.get("species")
    gbif_summary = check_ecological_plausibility(
        species_label=top_species,
        lat=lat,
        lon=lon,
        country=country,
        has_geo=has_geo,
    )
    gbif_summary["context_prior_delta"] = pred_out["context_prior_delta"]

    obs_record = Observation(
        id=obs_id,
        title=title or (audio_file_path.name if audio_file_path else image_file_path.name),
        audio_path=str(audio_file_path) if audio_file_path else None,
        image_path=str(image_file_path) if image_file_path else None,
        raw_spectrogram_path=str(raw_spec_path) if raw_spec_path else None,
        denoised_spectrogram_path=str(den_spec_path) if den_spec_path else None,
        enhanced_image_path=str(enh_img_path) if enh_img_path else None,
        saliency_image_path=str(sal_img_path) if sal_img_path else None,
        file_sha256="|".join(sha_parts) if sha_parts else None,
        image_phash=phash_val,
        country=country or None,
        lat=lat,
        lon=lon,
        season=(season or "unknown").lower(),
        time_of_day=(time_of_day or "unknown").lower(),
        has_geo=has_geo,
        has_time=has_time,
        has_audio=audio_file_path is not None,
        has_image=image_file_path is not None,
        audio_quality_score=audio_metrics["quality_score"] if audio_metrics else None,
        image_quality_score=img_metrics["quality_score"] if img_metrics else None,
        is_duplicate=is_dup,
        label_status="unlabelled",
    )

    obs_meta_for_adaption = {
        "title": obs_record.title,
        "has_audio": obs_record.has_audio,
        "has_image": obs_record.has_image,
        "country": obs_record.country,
        "lat": obs_record.lat,
        "lon": obs_record.lon,
        "season": obs_record.season,
        "time_of_day": obs_record.time_of_day,
    }
    adaption_res = generate_ecological_report(pred_out, obs_meta_for_adaption, gbif_summary)

    pred_record = Prediction(
        id=str(uuid.uuid4()),
        observation_id=obs_id,
        category=pred_out["category"],
        is_noise=pred_out["is_noise"],
        top_predictions=pred_out["top_predictions"],
        window_detections=pred_out["window_detections"],
        bio_signal_prob=pred_out["bio_signal_prob"],
        confidence=pred_out["confidence"],
        entropy=pred_out["entropy"],
        mahalanobis_distance=pred_out["mahalanobis_distance"],
        energy_score=pred_out["energy_score"],
        modality_weights=pred_out["modality_weights"],
        cross_modal_conflict=pred_out["cross_modal_conflict"],
        ecological_plausibility=gbif_summary,
        investigation_priority=pred_out["investigation_priority"],
        xai_payload=xai_payload,
        adaption_report=adaption_res["report"],
        fused_embedding=pred_out["fused_embedding"],
    )

    db.add(obs_record)
    db.add(pred_record)
    db.commit()
    db.refresh(obs_record)
    db.refresh(pred_record)

    bundle = _serialize_observation_bundle(obs_record, pred_record)
    bundle["adaption_meta"] = {
        "source": adaption_res["source"],
        "prompt_payload": adaption_res["prompt_payload"],
        "chat_url": adaption_res["chat_url"],
        "model": adaption_res["model"],
    }
    return bundle


@app.post("/api/analyze")
async def analyze_observation(
    audio: Optional[UploadFile] = File(default=None),
    image: Optional[UploadFile] = File(default=None),
    title: Optional[str] = Form(default=None),
    country: Optional[str] = Form(default=None),
    lat: Optional[float] = Form(default=None),
    lon: Optional[float] = Form(default=None),
    season: Optional[str] = Form(default="unknown"),
    time_of_day: Optional[str] = Form(default="unknown"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    if audio is None and image is None:
        raise HTTPException(status_code=400, detail="Provide at least one audio or image file.")

    obs_id = str(uuid.uuid4())
    obs_dir = UPLOADS_DIR / obs_id
    obs_dir.mkdir(parents=True, exist_ok=True)

    audio_path: Optional[Path] = None
    image_path: Optional[Path] = None

    if audio is not None and audio.filename:
        ext = Path(audio.filename).suffix or ".wav"
        audio_path = obs_dir / f"input_audio{ext}"
        audio_path.write_bytes(await audio.read())

    if image is not None and image.filename:
        ext = Path(image.filename).suffix or ".jpg"
        image_path = obs_dir / f"input_image{ext}"
        image_path.write_bytes(await image.read())

    try:
        return _run_analysis_pipeline(
            db=db,
            audio_file_path=audio_path,
            image_file_path=image_path,
            obs_id=obs_id,
            obs_dir=obs_dir,
            title=title,
            country=country,
            lat=lat,
            lon=lon,
            season=season,
            time_of_day=time_of_day,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/batch-demo-seed")
def batch_demo_seed(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Runs real inference on any files in ml_model/demo_samples/ if DB is empty.
    Never fabricates fake ML predictions.
    """
    demo_dir = ROOT_DIR / "ml_model" / "demo_samples"
    if not demo_dir.exists():
        return {"seeded": 0, "message": "ml_model/demo_samples/ not found; nothing seeded."}

    existing_count = db.query(Observation).count()
    if existing_count > 0:
        return {"seeded": 0, "message": f"Database already contains {existing_count} observation(s)."}

    files = [
        p for p in sorted(demo_dir.iterdir())
        if p.is_file() and p.suffix.lower() in {".wav", ".ogg", ".mp3", ".jpg", ".jpeg", ".png"}
    ]
    if not files:
        return {"seeded": 0, "message": "No media files found in ml_model/demo_samples/."}

    seeded = 0
    for fpath in files[:10]:
        obs_id = str(uuid.uuid4())
        obs_dir = UPLOADS_DIR / obs_id
        obs_dir.mkdir(parents=True, exist_ok=True)
        is_audio = fpath.suffix.lower() in {".wav", ".ogg", ".mp3"}
        dest = obs_dir / fpath.name
        dest.write_bytes(fpath.read_bytes())
        _run_analysis_pipeline(
            db=db,
            audio_file_path=dest if is_audio else None,
            image_file_path=None if is_audio else dest,
            obs_id=obs_id,
            obs_dir=obs_dir,
            title=f"[SAMPLE] {fpath.name}",
            country=None,
            lat=None,
            lon=None,
            season="unknown",
            time_of_day="unknown",
        )
        seeded += 1
    return {"seeded": seeded, "message": f"Ran real inference on {seeded} demo sample(s)."}


@app.get("/api/observations")
def list_observations(
    category: Optional[str] = Query(default=None),
    is_noise: Optional[bool] = Query(default=None),
    season: Optional[str] = Query(default=None),
    country: Optional[str] = Query(default=None),
    min_priority: Optional[float] = Query(default=None),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    q = db.query(Observation, Prediction).join(Prediction, Prediction.observation_id == Observation.id)
    if category:
        q = q.filter(Prediction.category == category)
    if is_noise is not None:
        q = q.filter(Prediction.is_noise == is_noise)
    if season:
        q = q.filter(Observation.season == season.lower())
    if country:
        q = q.filter(Observation.country.ilike(f"%{country}%"))
    if min_priority is not None:
        q = q.filter(Prediction.investigation_priority >= min_priority)
    if search:
        q = q.filter(Observation.title.ilike(f"%{search}%"))

    total = q.count()
    rows = q.order_by(desc(Observation.created_at)).offset(offset).limit(limit).all()

    items = []
    for obs, pred in rows:
        d_entry = db.query(DataStoreEntry).filter_by(observation_id=obs.id).first()
        r_entry = db.query(ResearchStoreEntry).filter_by(observation_id=obs.id).first()
        items.append(_serialize_observation_bundle(obs, pred, d_entry, r_entry))
    return {"total": total, "items": items}


@app.get("/api/observations/{obs_id}")
def get_observation_detail(obs_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    obs = db.query(Observation).filter_by(id=obs_id).first()
    if not obs:
        raise HTTPException(status_code=404, detail="Observation not found")
    pred = db.query(Prediction).filter_by(observation_id=obs.id).first()
    d_entry = db.query(DataStoreEntry).filter_by(observation_id=obs.id).first()
    r_entry = db.query(ResearchStoreEntry).filter_by(observation_id=obs.id).first()
    return _serialize_observation_bundle(obs, pred, d_entry, r_entry)


class HitlReviewRequest(BaseModel):
    observation_id: str
    prediction_id: str
    verdict: str  # "correct" | "fixed" | "not_possible"
    corrected_species: Optional[str] = None
    notes: Optional[str] = None


@app.post("/api/hitl/review")
def submit_hitl_review(body: HitlReviewRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    verdict = body.verdict.strip().lower()
    if verdict not in {"correct", "fixed", "not_possible"}:
        raise HTTPException(status_code=400, detail="verdict must be 'correct', 'fixed', or 'not_possible'.")

    obs = db.query(Observation).filter_by(id=body.observation_id).first()
    pred = db.query(Prediction).filter_by(id=body.prediction_id).first()
    if not obs or not pred:
        raise HTTPException(status_code=404, detail="Observation or Prediction not found.")

    # Remove any prior HITL entry for this observation so re-reviewing is clean
    db.query(DataStoreEntry).filter_by(observation_id=obs.id).delete()
    db.query(ResearchStoreEntry).filter_by(observation_id=obs.id).delete()

    if verdict in {"correct", "fixed"}:
        top_sp = pred.top_predictions[0]["species"] if pred.top_predictions else "unknown"
        final_label = (body.corrected_species or "").strip() if verdict == "fixed" else top_sp
        if verdict == "fixed" and not final_label:
            raise HTTPException(status_code=400, detail="corrected_species is required when verdict is 'fixed'.")

        entry = DataStoreEntry(
            id=str(uuid.uuid4()),
            observation_id=obs.id,
            prediction_id=pred.id,
            human_verdict=verdict,
            original_category=pred.category,
            final_species_label=final_label,
            reviewer_notes=body.notes,
            explanation_snapshot={
                "confidence": pred.confidence,
                "mahalanobis_distance": pred.mahalanobis_distance,
                "energy_score": pred.energy_score,
                "modality_weights": pred.modality_weights,
            },
        )
        obs.label_status = "labelled"
        db.add(entry)
        db.commit()
        return {"status": "saved_to_data_store", "id": entry.id, "final_species_label": final_label}

    # "not_possible" -> research_store
    is_artefact = bool(
        pred.is_noise
        or pred.bio_signal_prob < 0.45
        or (obs.audio_quality_score is not None and obs.audio_quality_score < 0.35)
        or (obs.image_quality_score is not None and obs.image_quality_score < 0.35)
    )
    r_entry = ResearchStoreEntry(
        id=str(uuid.uuid4()),
        observation_id=obs.id,
        prediction_id=pred.id,
        novelty_score=round(float(pred.mahalanobis_distance), 4),
        investigation_priority=pred.investigation_priority,
        is_likely_artefact=is_artefact,
        status="queued",
        notes=body.notes,
    )
    obs.label_status = "unlabelled"
    db.add(r_entry)
    db.commit()
    return {"status": "saved_to_research_store", "id": r_entry.id}


class ResearchStatusUpdate(BaseModel):
    status: str
    notes: Optional[str] = None


@app.patch("/api/stores/research/{entry_id}")
def update_research_status(entry_id: str, body: ResearchStatusUpdate, db: Session = Depends(get_db)) -> Dict[str, Any]:
    if body.status not in {"queued", "investigating", "resolved"}:
        raise HTTPException(status_code=400, detail="Invalid status.")
    entry = db.query(ResearchStoreEntry).filter_by(id=entry_id).first()
    if not entry:
        raise HTTPException(status_code=404, detail="Research entry not found.")
    entry.status = body.status
    if body.notes is not None:
        entry.notes = body.notes
    db.commit()
    return {"id": entry.id, "status": entry.status}


@app.get("/api/stores/data")
def get_data_store(db: Session = Depends(get_db)) -> Dict[str, Any]:
    rows = (
        db.query(DataStoreEntry, Observation, Prediction)
        .join(Observation, Observation.id == DataStoreEntry.observation_id)
        .join(Prediction, Prediction.id == DataStoreEntry.prediction_id)
        .order_by(desc(DataStoreEntry.created_at))
        .all()
    )
    return {
        "total": len(rows),
        "items": [
            {
                "id": d.id,
                "observation_id": d.observation_id,
                "prediction_id": d.prediction_id,
                "title": obs.title,
                "human_verdict": d.human_verdict,
                "original_category": d.original_category,
                "final_species_label": d.final_species_label,
                "reviewer_notes": d.reviewer_notes,
                "exported_to_adaption": d.exported_to_adaption,
                "created_at": d.created_at.isoformat() if d.created_at else None,
            }
            for d, obs, pred in rows
        ],
    }


@app.get("/api/stores/research")
def get_research_store(db: Session = Depends(get_db)) -> Dict[str, Any]:
    rows = (
        db.query(ResearchStoreEntry, Observation, Prediction)
        .join(Observation, Observation.id == ResearchStoreEntry.observation_id)
        .join(Prediction, Prediction.id == ResearchStoreEntry.prediction_id)
        .order_by(desc(ResearchStoreEntry.investigation_priority), desc(ResearchStoreEntry.novelty_score))
        .all()
    )
    return {
        "total": len(rows),
        "items": [
            {
                "id": r.id,
                "observation_id": r.observation_id,
                "prediction_id": r.prediction_id,
                "title": obs.title,
                "category": pred.category,
                "is_noise": pred.is_noise,
                "novelty_score": r.novelty_score,
                "investigation_priority": r.investigation_priority,
                "is_likely_artefact": r.is_likely_artefact,
                "cluster_id": r.cluster_id,
                "cluster_x": r.cluster_x,
                "cluster_y": r.cluster_y,
                "status": r.status,
                "notes": r.notes,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r, obs, pred in rows
        ],
    }


@app.post("/api/clusters/recompute")
def recompute_clusters(db: Session = Depends(get_db)) -> Dict[str, Any]:
    rows = (
        db.query(ResearchStoreEntry, Observation, Prediction)
        .join(Observation, Observation.id == ResearchStoreEntry.observation_id)
        .join(Prediction, Prediction.id == ResearchStoreEntry.prediction_id)
        .all()
    )
    samples = []
    for r, obs, pred in rows:
        if not pred.fused_embedding:
            continue
        qual = obs.audio_quality_score if obs.audio_quality_score is not None else (obs.image_quality_score or 0.7)
        dom_mod = "multimodal" if (obs.has_audio and obs.has_image) else ("audio" if obs.has_audio else "image")
        samples.append(
            {
                "id": r.id,
                "embedding": pred.fused_embedding,
                "novelty_score": r.novelty_score,
                "investigation_priority": r.investigation_priority,
                "bio_signal_prob": pred.bio_signal_prob,
                "quality_score": qual,
                "is_noise": pred.is_noise,
                "dominant_modality": dom_mod,
            }
        )

    res = cluster_research_embeddings(samples)
    point_map = {p["id"]: p for p in res["points"]}
    for r, _, _ in rows:
        if r.id in point_map:
            pt = point_map[r.id]
            r.cluster_id = pt["cluster_id"]
            r.cluster_x = pt["cluster_x"]
            r.cluster_y = pt["cluster_y"]
            r.is_likely_artefact = pt["is_likely_artefact"]

    db.query(UnknownCluster).delete()
    for c in res["clusters"]:
        db.add(
            UnknownCluster(
                cluster_id=c["cluster_id"],
                label=c["label"],
                sample_count=c["sample_count"],
                avg_novelty=c["avg_novelty"],
                avg_priority=c["avg_priority"],
                dominant_modality=c["dominant_modality"],
                is_artefact_cluster=c["is_artefact_cluster"],
                centroid_json=c["centroid"],
                updated_at=datetime.now(timezone.utc),
            )
        )
    db.commit()
    return {"method": res["method"], "clusters_count": len(res["clusters"]), "points_count": len(res["points"])}


@app.get("/api/clusters")
def get_clusters(db: Session = Depends(get_db)) -> Dict[str, Any]:
    clusters = db.query(UnknownCluster).order_by(UnknownCluster.cluster_id).all()
    rows = (
        db.query(ResearchStoreEntry, Observation, Prediction)
        .join(Observation, Observation.id == ResearchStoreEntry.observation_id)
        .join(Prediction, Prediction.id == ResearchStoreEntry.prediction_id)
        .all()
    )
    points = [
        {
            "id": r.id,
            "observation_id": r.observation_id,
            "title": obs.title,
            "category": pred.category,
            "cluster_id": r.cluster_id,
            "cluster_x": r.cluster_x,
            "cluster_y": r.cluster_y,
            "novelty_score": r.novelty_score,
            "investigation_priority": r.investigation_priority,
            "is_likely_artefact": r.is_likely_artefact,
            "status": r.status,
        }
        for r, obs, pred in rows
        if r.cluster_x is not None and r.cluster_y is not None
    ]
    return {
        "clusters": [
            {
                "cluster_id": c.cluster_id,
                "label": c.label,
                "sample_count": c.sample_count,
                "avg_novelty": c.avg_novelty,
                "avg_priority": c.avg_priority,
                "dominant_modality": c.dominant_modality,
                "is_artefact_cluster": c.is_artefact_cluster,
            }
            for c in clusters
        ],
        "points": points,
    }


class RegisterSpeciesRequest(BaseModel):
    species_name: str
    scientific_name: Optional[str] = ""
    common_name: Optional[str] = ""
    family: Optional[str] = ""
    genus: Optional[str] = ""
    taxonomic_rank: Optional[str] = "SPECIES"
    cluster_id: Optional[int] = None
    research_ids: Optional[List[str]] = None
    notes: Optional[str] = None


@app.post("/api/research/register-species")
def register_species_endpoint(body: RegisterSpeciesRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    if not body.research_ids and body.cluster_id is None:
        raise HTTPException(
            status_code=400,
            detail="Provide either cluster_id or at least one research_ids entry.",
        )

    q = (
        db.query(ResearchStoreEntry, Observation, Prediction)
        .join(Observation, Observation.id == ResearchStoreEntry.observation_id)
        .join(Prediction, Prediction.id == ResearchStoreEntry.prediction_id)
    )
    if body.research_ids:
        q = q.filter(ResearchStoreEntry.id.in_(body.research_ids))
    elif body.cluster_id is not None:
        q = q.filter(ResearchStoreEntry.cluster_id == body.cluster_id)

    rows = q.all()
    embeddings = [pred.fused_embedding for _, _, pred in rows if pred.fused_embedding]
    if not embeddings:
        raise HTTPException(
            status_code=400,
            detail="No fused embeddings found for the selected research items or cluster.",
        )

    try:
        reg_res = register_new_species(
            bundle_dir=BUNDLE_DIR,
            species_name=body.species_name,
            fused_embeddings=embeddings,
            scientific_name=body.scientific_name or "",
            common_name=body.common_name or "",
            family=body.family or "",
            genus=body.genus or "",
            taxonomic_rank=body.taxonomic_rank or "SPECIES",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Hot-reload predictor & refresh audit run
    get_predictor().reload_bundle()
    seed_model_audit()

    # Mark research items resolved & log to data_store
    for r_entry, obs, pred in rows:
        r_entry.status = "resolved"
        obs.label_status = "labelled"
        if body.notes:
            r_entry.notes = body.notes

        existing_ds = db.query(DataStoreEntry).filter_by(observation_id=obs.id).first()
        if existing_ds:
            db.delete(existing_ds)
        db.add(
            DataStoreEntry(
                id=str(uuid.uuid4()),
                observation_id=obs.id,
                prediction_id=pred.id,
                human_verdict="fixed",
                original_category=pred.category,
                final_species_label=reg_res["species_key"],
                reviewer_notes=body.notes or f"Registered via continual learning ({reg_res['scientific_name']})",
                explanation_snapshot={
                    "confidence": pred.confidence,
                    "mahalanobis_distance": pred.mahalanobis_distance,
                    "energy_score": pred.energy_score,
                    "modality_weights": pred.modality_weights,
                },
            )
        )

    db.add(
        RegisteredSpecies(
            id=str(uuid.uuid4()),
            species_key=reg_res["species_key"],
            scientific_name=reg_res["scientific_name"] or None,
            source_cluster_id=body.cluster_id,
            sample_count=reg_res["sample_count"],
            registered_by="scientist",
            notes=body.notes,
        )
    )
    db.commit()

    return {
        "status": "registered",
        "resolved_count": len(rows),
        **reg_res,
    }


@app.get("/api/research/registered-species")
def list_registered_species(db: Session = Depends(get_db)) -> Dict[str, Any]:
    rows = db.query(RegisteredSpecies).order_by(desc(RegisteredSpecies.created_at)).all()
    return {
        "total": len(rows),
        "items": [
            {
                "id": r.id,
                "species_key": r.species_key,
                "scientific_name": r.scientific_name,
                "source_cluster_id": r.source_cluster_id,
                "sample_count": r.sample_count,
                "registered_by": r.registered_by,
                "notes": r.notes,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ],
    }


@app.get("/api/analytics/trends")
def analytics_trends(db: Session = Depends(get_db)) -> Dict[str, Any]:
    rows = db.query(Observation, Prediction).join(Prediction, Prediction.observation_id == Observation.id).all()
    total = len(rows)
    research_count = db.query(ResearchStoreEntry).count()
    data_count = db.query(DataStoreEntry).count()

    cat_counts: Dict[str, int] = {}
    species_counts: Dict[str, int] = {}
    season_counts: Dict[str, int] = {}
    time_counts: Dict[str, int] = {}
    country_counts: Dict[str, int] = {}
    plausibility_counts: Dict[str, int] = {}
    noise_count = 0
    scatter: List[Dict[str, Any]] = []

    for obs, pred in rows:
        cat_counts[pred.category] = cat_counts.get(pred.category, 0) + 1
        if pred.is_noise:
            noise_count += 1
        top_sp = pred.top_predictions[0]["species"] if pred.top_predictions else "unknown"
        species_counts[top_sp] = species_counts.get(top_sp, 0) + 1

        s_key = obs.season or "unknown"
        season_counts[s_key] = season_counts.get(s_key, 0) + 1
        t_key = obs.time_of_day or "unknown"
        time_counts[t_key] = time_counts.get(t_key, 0) + 1
        c_key = obs.country or "Unspecified"
        country_counts[c_key] = country_counts.get(c_key, 0) + 1

        p_status = (pred.ecological_plausibility or {}).get("status", "skipped")
        plausibility_counts[p_status] = plausibility_counts.get(p_status, 0) + 1

        scatter.append(
            {
                "observation_id": obs.id,
                "title": obs.title,
                "category": pred.category,
                "confidence": pred.confidence,
                "mahalanobis_distance": pred.mahalanobis_distance,
                "investigation_priority": pred.investigation_priority,
            }
        )

    known_count = cat_counts.get("KNOWN_SPECIES", 0)
    unknown_flagged = (
        cat_counts.get("UNKNOWN_SPECIES", 0)
        + cat_counts.get("UNFAMILIAR_OBSERVATION", 0)
        + cat_counts.get("AMBIGUOUS_CONFLICT", 0)
    )
    avg_conf = round(float(sum(p.confidence for _, p in rows) / total), 4) if total else 0.0
    avg_prio = round(float(sum(p.investigation_priority for _, p in rows) / total), 4) if total else 0.0

    return {
        "kpis": {
            "total_observations": total,
            "known_detections": known_count,
            "unknown_flagged": unknown_flagged,
            "noise_rejected": noise_count,
            "noise_rejection_rate": round(noise_count / total, 4) if total else 0.0,
            "research_queue_size": research_count,
            "data_store_size": data_count,
            "avg_confidence": avg_conf,
            "avg_priority": avg_prio,
        },
        "category_breakdown": [{"name": k, "value": v} for k, v in cat_counts.items()],
        "species_counts": [{"name": k, "value": v} for k, v in species_counts.items()],
        "by_season": [{"name": k, "value": v} for k, v in season_counts.items()],
        "by_time_of_day": [{"name": k, "value": v} for k, v in time_counts.items()],
        "by_country": [{"name": k, "value": v} for k, v in country_counts.items()],
        "ecological_plausibility": [{"name": k, "value": v} for k, v in plausibility_counts.items()],
        "confidence_vs_novelty": scatter,
    }


@app.get("/api/adaption/export-jsonl")
def export_adaption_jsonl(db: Session = Depends(get_db)):
    rows = db.query(DataStoreEntry).all()
    entries = [
        {
            "original_category": r.original_category,
            "final_species_label": r.final_species_label,
            "human_verdict": r.human_verdict,
            "reviewer_notes": r.reviewer_notes,
            "explanation_snapshot": r.explanation_snapshot,
        }
        for r in rows
    ]
    out_path = EXPORTS_DIR / "adaption_hitl_dataset.jsonl"
    export_hitl_jsonl(entries, out_path)
    return FileResponse(out_path, filename="adaption_hitl_dataset.jsonl", media_type="application/jsonl")


@app.post("/api/adaption/upload")
def upload_adaption_dataset(db: Session = Depends(get_db)) -> Dict[str, Any]:
    rows = db.query(DataStoreEntry).all()
    if not rows:
        return {"uploaded": False, "reason": "DATA Store is empty; review at least one observation first."}
    entries = [
        {
            "original_category": r.original_category,
            "final_species_label": r.final_species_label,
            "human_verdict": r.human_verdict,
            "reviewer_notes": r.reviewer_notes,
            "explanation_snapshot": r.explanation_snapshot,
        }
        for r in rows
    ]
    out_path = EXPORTS_DIR / "adaption_hitl_dataset.jsonl"
    export_hitl_jsonl(entries, out_path)
    res = upload_hitl_jsonl(out_path)
    if res.get("uploaded"):
        for r in rows:
            r.exported_to_adaption = True
        db.commit()
    return res
