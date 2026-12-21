"""
Database connection and SQLAlchemy ORM models for Neon PostgreSQL (with psycopg3).
Falls back cleanly to local SQLite only if DATABASE_URL is unset so local
development and smoke tests never fabricate credentials.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


BACKEND_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = BACKEND_DIR.parent.parent / "ml_model" / "model_bundle"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class Observation(Base):
    __tablename__ = "observations"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    title = Column(Text, nullable=True)
    audio_path = Column(Text, nullable=True)
    image_path = Column(Text, nullable=True)
    raw_spectrogram_path = Column(Text, nullable=True)
    denoised_spectrogram_path = Column(Text, nullable=True)
    enhanced_image_path = Column(Text, nullable=True)
    saliency_image_path = Column(Text, nullable=True)
    file_sha256 = Column(Text, nullable=True)
    image_phash = Column(Text, nullable=True)
    country = Column(Text, nullable=True)
    lat = Column(Float, nullable=True)
    lon = Column(Float, nullable=True)
    season = Column(String(32), default="unknown")
    time_of_day = Column(String(32), default="unknown")
    has_geo = Column(Boolean, default=False, nullable=False)
    has_time = Column(Boolean, default=False, nullable=False)
    has_audio = Column(Boolean, default=False, nullable=False)
    has_image = Column(Boolean, default=False, nullable=False)
    audio_quality_score = Column(Float, nullable=True)
    image_quality_score = Column(Float, nullable=True)
    is_duplicate = Column(Boolean, default=False, nullable=False)
    label_status = Column(String(32), default="unlabelled", nullable=False)


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    observation_id = Column(String(36), ForeignKey("observations.id", ondelete="CASCADE"), nullable=False)
    category = Column(String(64), nullable=False)
    is_noise = Column(Boolean, default=False, nullable=False)
    top_predictions = Column(JSON, nullable=False)
    window_detections = Column(JSON, default=list, nullable=False)
    bio_signal_prob = Column(Float, nullable=False)
    confidence = Column(Float, nullable=False)
    entropy = Column(Float, nullable=False)
    mahalanobis_distance = Column(Float, nullable=False)
    energy_score = Column(Float, nullable=False)
    modality_weights = Column(JSON, nullable=False)
    cross_modal_conflict = Column(Boolean, default=False, nullable=False)
    ecological_plausibility = Column(JSON, default=dict, nullable=False)
    investigation_priority = Column(Float, default=0.0, nullable=False)
    xai_payload = Column(JSON, default=dict, nullable=False)
    adaption_report = Column(Text, nullable=True)
    fused_embedding = Column(JSON, default=list, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)


class DataStoreEntry(Base):
    __tablename__ = "data_store"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    observation_id = Column(String(36), ForeignKey("observations.id", ondelete="CASCADE"), nullable=False)
    prediction_id = Column(String(36), ForeignKey("predictions.id", ondelete="CASCADE"), nullable=False)
    human_verdict = Column(String(32), nullable=False)  # correct | fixed
    original_category = Column(String(64), nullable=False)
    final_species_label = Column(String(128), nullable=False)
    reviewer_notes = Column(Text, nullable=True)
    explanation_snapshot = Column(JSON, default=dict, nullable=False)
    exported_to_adaption = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)


class ResearchStoreEntry(Base):
    __tablename__ = "research_store"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    observation_id = Column(String(36), ForeignKey("observations.id", ondelete="CASCADE"), nullable=False)
    prediction_id = Column(String(36), ForeignKey("predictions.id", ondelete="CASCADE"), nullable=False)
    novelty_score = Column(Float, nullable=False)
    investigation_priority = Column(Float, nullable=False)
    is_likely_artefact = Column(Boolean, default=False, nullable=False)
    cluster_id = Column(Integer, nullable=True)
    cluster_x = Column(Float, nullable=True)
    cluster_y = Column(Float, nullable=True)
    status = Column(String(32), default="queued", nullable=False)  # queued | investigating | resolved
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)


class UnknownCluster(Base):
    __tablename__ = "unknown_clusters"

    cluster_id = Column(Integer, primary_key=True)
    label = Column(Text, nullable=False)
    sample_count = Column(Integer, nullable=False)
    avg_novelty = Column(Float, nullable=False)
    avg_priority = Column(Float, nullable=False)
    dominant_modality = Column(String(32), nullable=False)
    is_artefact_cluster = Column(Boolean, default=False, nullable=False)
    centroid_json = Column(JSON, default=list, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)


class ModelAuditRun(Base):
    __tablename__ = "model_audit_runs"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    run_name = Column(String(128), unique=True, nullable=False)
    metrics = Column(JSON, nullable=False)
    data_quality_report = Column(JSON, nullable=False)
    config_snapshot = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)


class RegisteredSpecies(Base):
    __tablename__ = "registered_species"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    species_key = Column(String(128), unique=True, nullable=False)
    scientific_name = Column(Text, nullable=True)
    source_cluster_id = Column(Integer, nullable=True)
    sample_count = Column(Integer, default=1, nullable=False)
    registered_by = Column(String(128), default="scientist", nullable=False)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)


def _normalize_db_url(raw_url: str) -> str:
    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://") and "+psycopg" not in url:
        url = "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def create_db_engine():
    raw_url = os.getenv("DATABASE_URL", "").strip()
    if raw_url:
        db_url = _normalize_db_url(raw_url)
        engine = create_engine(
            db_url,
            pool_pre_ping=True,
            pool_recycle=300,
            pool_size=5,
            max_overflow=5,
        )
        return engine, "neon_postgres"
    sqlite_path = BACKEND_DIR / "local_dev.db"
    engine = create_engine(
        f"sqlite:///{sqlite_path}",
        connect_args={"check_same_thread": False},
    )
    return engine, "sqlite_fallback"


engine, DB_BACKEND = create_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    """Create tables idempotently and seed model_audit_runs from model_bundle."""
    Base.metadata.create_all(bind=engine)
    seed_model_audit()


def seed_model_audit() -> None:
    cfg_path = BUNDLE_DIR / "model_config.json"
    dqr_path = BUNDLE_DIR / "data_quality_report.json"
    if not (cfg_path.exists() and dqr_path.exists()):
        return

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(dqr_path, "r", encoding="utf-8") as f:
        dqr = json.load(f)

    run_key = str(cfg.get("version") or "v2-multimodal-real")
    db = SessionLocal()
    try:
        existing = db.query(ModelAuditRun).filter_by(run_name=run_key).first()
        if existing is None:
            run = ModelAuditRun(
                id=_new_uuid(),
                run_name=run_key,
                metrics=cfg.get("metrics", {}),
                data_quality_report=dqr,
                config_snapshot=cfg,
            )
            db.add(run)
        else:
            existing.metrics = cfg.get("metrics", {})
            existing.data_quality_report = dqr
            existing.config_snapshot = cfg
        db.commit()
    finally:
        db.close()


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
