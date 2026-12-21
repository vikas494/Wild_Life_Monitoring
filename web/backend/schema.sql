-- Beyond the Canopy — Neon PostgreSQL Schema (idempotent)

CREATE TABLE IF NOT EXISTS observations (
    id UUID PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    title TEXT,
    audio_path TEXT,
    image_path TEXT,
    raw_spectrogram_path TEXT,
    denoised_spectrogram_path TEXT,
    enhanced_image_path TEXT,
    saliency_image_path TEXT,
    file_sha256 TEXT,
    image_phash TEXT,
    country TEXT,
    lat DOUBLE PRECISION,
    lon DOUBLE PRECISION,
    season TEXT DEFAULT 'unknown',
    time_of_day TEXT DEFAULT 'unknown',
    has_geo BOOLEAN NOT NULL DEFAULT FALSE,
    has_time BOOLEAN NOT NULL DEFAULT FALSE,
    has_audio BOOLEAN NOT NULL DEFAULT FALSE,
    has_image BOOLEAN NOT NULL DEFAULT FALSE,
    audio_quality_score DOUBLE PRECISION,
    image_quality_score DOUBLE PRECISION,
    is_duplicate BOOLEAN NOT NULL DEFAULT FALSE,
    label_status TEXT NOT NULL DEFAULT 'unlabelled'
);

CREATE TABLE IF NOT EXISTS predictions (
    id UUID PRIMARY KEY,
    observation_id UUID NOT NULL REFERENCES observations(id) ON DELETE CASCADE,
    category TEXT NOT NULL,
    is_noise BOOLEAN NOT NULL DEFAULT FALSE,
    top_predictions JSONB NOT NULL,
    window_detections JSONB NOT NULL DEFAULT '[]'::jsonb,
    bio_signal_prob DOUBLE PRECISION NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,
    entropy DOUBLE PRECISION NOT NULL,
    mahalanobis_distance DOUBLE PRECISION NOT NULL,
    energy_score DOUBLE PRECISION NOT NULL,
    modality_weights JSONB NOT NULL,
    cross_modal_conflict BOOLEAN NOT NULL DEFAULT FALSE,
    ecological_plausibility JSONB NOT NULL DEFAULT '{}'::jsonb,
    investigation_priority DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    xai_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    adaption_report TEXT,
    fused_embedding JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS data_store (
    id UUID PRIMARY KEY,
    observation_id UUID NOT NULL REFERENCES observations(id) ON DELETE CASCADE,
    prediction_id UUID NOT NULL REFERENCES predictions(id) ON DELETE CASCADE,
    human_verdict TEXT NOT NULL,
    original_category TEXT NOT NULL,
    final_species_label TEXT NOT NULL,
    reviewer_notes TEXT,
    explanation_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
    exported_to_adaption BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS research_store (
    id UUID PRIMARY KEY,
    observation_id UUID NOT NULL REFERENCES observations(id) ON DELETE CASCADE,
    prediction_id UUID NOT NULL REFERENCES predictions(id) ON DELETE CASCADE,
    novelty_score DOUBLE PRECISION NOT NULL,
    investigation_priority DOUBLE PRECISION NOT NULL,
    is_likely_artefact BOOLEAN NOT NULL DEFAULT FALSE,
    cluster_id INTEGER,
    cluster_x DOUBLE PRECISION,
    cluster_y DOUBLE PRECISION,
    status TEXT NOT NULL DEFAULT 'queued',
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS unknown_clusters (
    cluster_id INTEGER PRIMARY KEY,
    label TEXT NOT NULL,
    sample_count INTEGER NOT NULL,
    avg_novelty DOUBLE PRECISION NOT NULL,
    avg_priority DOUBLE PRECISION NOT NULL,
    dominant_modality TEXT NOT NULL,
    is_artefact_cluster BOOLEAN NOT NULL DEFAULT FALSE,
    centroid_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS model_audit_runs (
    id UUID PRIMARY KEY,
    run_name TEXT NOT NULL UNIQUE,
    metrics JSONB NOT NULL,
    data_quality_report JSONB NOT NULL,
    config_snapshot JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS registered_species (
    id UUID PRIMARY KEY,
    species_key TEXT NOT NULL UNIQUE,
    scientific_name TEXT,
    source_cluster_id INTEGER,
    sample_count INTEGER NOT NULL DEFAULT 1,
    registered_by TEXT NOT NULL DEFAULT 'scientist',
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
