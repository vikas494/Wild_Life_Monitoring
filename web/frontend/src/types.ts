export type CategoryType =
  | "KNOWN_SPECIES"
  | "UNKNOWN_SPECIES"
  | "AMBIGUOUS_CONFLICT"
  | "UNFAMILIAR_OBSERVATION";

export interface TopPrediction {
  species: string;
  class_id: number;
  probability: number;
  scientific_name?: string;
  common_name?: string;
  family?: string;
  genus?: string;
  taxonomic_rank?: string;
  lineage?: string;
}

export interface WindowDetection {
  window_index: number;
  start_sec: number;
  end_sec: number;
  top_species: string;
  scientific_name?: string;
  common_name?: string;
  confidence: number;
  bio_signal_prob: number;
  mahalanobis_distance: number;
  energy_score: number;
  category: CategoryType;
}

export interface EcologicalPlausibility {
  status: "plausible" | "unusual_range" | "no_data" | "offline" | "skipped";
  occurrence_count: number | null;
  country_match: boolean | null;
  query_taxon: string | null;
  message: string;
  context_prior_delta?: {
    has_geo: boolean;
    has_time: boolean;
    confidence_delta: number;
    top1_changed_by_context: boolean;
  };
}

export interface XaiPayload {
  modality_attribution: { audio: number; image: number; context: number };
  context_prior_effect: {
    has_geo: boolean;
    has_time: boolean;
    confidence_delta: number;
    top1_changed_by_context: boolean;
  };
  ood_metrics: {
    mahalanobis_distance: number;
    maha_threshold: number;
    unfamiliar_maha_threshold: number;
    energy_score: number;
    energy_threshold: number;
    entropy: number;
    bio_signal_prob: number;
    noise_threshold: number;
  };
  cross_modal_conflict: boolean;
  quality_scores: { audio: number | null; image: number | null };
  audio_xai?: {
    peak_frequency_hz: number;
    active_time_window_sec: [number, number];
    active_frame_ratio: number;
  } | null;
  image_xai?: {
    method: string;
    grid_size: number;
    most_sensitive_patch: { row: number; col: number };
    max_probability_drop: number;
  } | null;
}

export interface ObservationRecord {
  id: string;
  created_at: string;
  title: string;
  audio_url: string | null;
  image_url: string | null;
  raw_spectrogram_url: string | null;
  denoised_spectrogram_url: string | null;
  enhanced_image_url: string | null;
  saliency_image_url: string | null;
  file_sha256: string | null;
  image_phash: string | null;
  country: string | null;
  lat: number | null;
  lon: number | null;
  season: string;
  time_of_day: string;
  has_geo: boolean;
  has_time: boolean;
  has_audio: boolean;
  has_image: boolean;
  audio_quality_score: number | null;
  image_quality_score: number | null;
  is_duplicate: boolean;
  label_status: string;
}

export interface PredictionRecord {
  id: string;
  observation_id: string;
  category: CategoryType;
  is_noise: boolean;
  top_predictions: TopPrediction[];
  window_detections: WindowDetection[];
  bio_signal_prob: number;
  confidence: number;
  entropy: number;
  mahalanobis_distance: number;
  energy_score: number;
  modality_weights: { audio: number; image: number; context: number };
  cross_modal_conflict: boolean;
  ecological_plausibility: EcologicalPlausibility;
  investigation_priority: number;
  xai_payload: XaiPayload;
  adaption_report: string | null;
  created_at: string;
}

export interface HitlStatus {
  store: "data_store" | "research_store";
  verdict: string;
  final_species_label?: string;
  status?: string;
  cluster_id?: number | null;
  notes?: string | null;
}

export interface ObservationBundle {
  observation: ObservationRecord;
  prediction: PredictionRecord;
  hitl: HitlStatus | null;
  adaption_chat_url: string;
  adaption_meta?: {
    source: string;
    prompt_payload: string;
    chat_url: string;
    model: string;
  };
}

export interface HealthResponse {
  status: string;
  db_connected: boolean;
  db_backend: string;
  ml_bundle_loaded: boolean;
  adaption_configured: boolean;
  adaption_chat_url: string;
  device: string;
  active_class_count: number;
}
