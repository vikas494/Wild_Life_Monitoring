"""
Beyond the Canopy — Predictor & Open-Set Gate.
Loads ml_model/model_bundle/ dynamically via inference.py, runs single- and
multi-window inference, computes calibrated metrics, Mahalanobis distance,
Energy score, modality weights, cross-modal conflict, and 4-category classification.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from ml_model.model_bundle.inference import load_bundle


BUNDLE_DIR = Path(__file__).resolve().parent / "model_bundle"
BIO_NOISE_THRESHOLD = 0.45


def build_context_vector(
    cfg: Dict[str, Any],
    season: Optional[str] = None,
    time_of_day: Optional[str] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
) -> Tuple[np.ndarray, bool, bool]:
    """
    Build the 17-d context vector matching model_config.json:
      - 6 season one-hot
      - 5 time_of_day one-hot
      - 6 geo/time continuous flags: [has_geo, has_time, lat_norm, lon_norm, sin_lat, cos_lat]
    """
    seasons: List[str] = cfg["seasons"]
    times: List[str] = cfg["times"]

    s_val = (season or "unknown").strip().lower()
    if s_val not in seasons:
        s_val = "unknown"
    t_val = (time_of_day or "unknown").strip().lower()
    if t_val not in times:
        t_val = "unknown"

    s_vec = [1.0 if s == s_val else 0.0 for s in seasons]
    t_vec = [1.0 if t == t_val else 0.0 for t in times]

    has_geo = lat is not None and lon is not None and not (math.isnan(lat) or math.isnan(lon))
    has_time = (s_val != "unknown") or (t_val != "unknown")

    if has_geo:
        lat_f = float(np.clip(lat, -90.0, 90.0))
        lon_f = float(np.clip(lon, -180.0, 180.0))
        lat_rad = math.radians(lat_f)
        geo_feats = [
            1.0,
            1.0 if has_time else 0.0,
            lat_f / 90.0,
            lon_f / 180.0,
            math.sin(lat_rad),
            math.cos(lat_rad),
        ]
    else:
        geo_feats = [0.0, 1.0 if has_time else 0.0, 0.0, 0.0, 0.0, 0.0]

    vec = np.array(s_vec + t_vec + geo_feats, dtype=np.float32)
    expected_dim = int(cfg["ctx_dim"])
    if len(vec) != expected_dim:
        vec = np.pad(vec[:expected_dim], (0, max(0, expected_dim - len(vec))))
    return vec, has_geo, has_time


class BeyondTheCanopyPredictor:
    """Wrapper around BeyondTheCanopyNet and open-set statistics."""

    def __init__(self, bundle_dir: str | Path = BUNDLE_DIR, device: Optional[str] = None):
        self.bundle_dir = Path(bundle_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.reload_bundle()

    def reload_bundle(self) -> None:
        """Load (or hot-reload) weights, config, and open-set prototypes from bundle_dir."""
        self.net, self.cfg, self.stats = load_bundle(str(self.bundle_dir), device=self.device)

        self.id2species: Dict[int, str] = {int(k): v for k, v in self.cfg["id2species"].items()}
        self.taxonomy_map: Dict[int, Dict[str, Any]] = {
            int(k): v for k, v in self.cfg.get("taxonomy_map", {}).items()
        }
        self.num_classes = int(self.cfg["num_classes"])
        self.audio_dim = int(self.cfg["audio_dim"])
        self.img_dim = int(self.cfg["img_dim"])

        self.prototypes = np.asarray(self.stats["prototypes"], dtype=np.float32)
        self.precision = np.asarray(self.stats["precision"], dtype=np.float32)
        self.maha_thresh = float(self.stats["maha_thresh"][0])
        self.eng_thresh = float(self.stats["eng_thresh"][0])
        self.unfamiliar_maha_thresh = float(self.stats["unfamiliar_maha_thresh"][0])
        if hasattr(self.stats, "close"):
            self.stats.close()

    def _enrich_species(self, class_id: int) -> Dict[str, Any]:
        """Return full taxonomic metadata for a class ID from taxonomy_map."""
        tax = self.taxonomy_map.get(class_id, {})
        sci = tax.get("scientific_name") or self.id2species.get(class_id, "unknown")
        lineage_parts = [
            tax[k] for k in ("kingdom", "phylum", "class", "order", "family", "genus") if tax.get(k)
        ]
        return {
            "scientific_name": sci,
            "common_name": tax.get("common_name") or "",
            "family": tax.get("family") or "",
            "genus": tax.get("genus") or "",
            "taxonomic_rank": tax.get("taxonomic_rank") or "SPECIES",
            "lineage": " > ".join(lineage_parts),
        }

    def _mahalanobis(self, fused_vec: np.ndarray) -> Tuple[float, int]:
        """Compute minimum Mahalanobis distance to known class prototypes."""
        diffs = self.prototypes - fused_vec[None, :]  # (C, D)
        dists_sq = np.einsum("cd,dd,cd->c", diffs, self.precision, diffs)
        dists_sq = np.maximum(dists_sq, 0.0)
        dists = np.sqrt(dists_sq)
        min_idx = int(np.argmin(dists))
        return float(dists[min_idx]), min_idx

    def _forward_single(
        self,
        a_emb: Optional[np.ndarray],
        i_emb: Optional[np.ndarray],
        c_vec: np.ndarray,
    ) -> Dict[str, Any]:
        """Run a single forward pass and extract logits, bio_prob, fused, weights, and head outputs."""
        m_a_val = 1.0 if a_emb is not None else 0.0
        m_i_val = 1.0 if i_emb is not None else 0.0

        a_arr = np.zeros(self.audio_dim, dtype=np.float32) if a_emb is None else np.asarray(a_emb, dtype=np.float32)
        i_arr = np.zeros(self.img_dim, dtype=np.float32) if i_emb is None else np.asarray(i_emb, dtype=np.float32)

        a_t = torch.from_numpy(a_arr).unsqueeze(0).to(self.device)
        i_t = torch.from_numpy(i_arr).unsqueeze(0).to(self.device)
        c_t = torch.from_numpy(c_vec).unsqueeze(0).to(self.device)
        m_a_t = torch.tensor([m_a_val], dtype=torch.float32, device=self.device)
        m_i_t = torch.tensor([m_i_val], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            logits, bio_logit, fused, w = self.net(a_t, i_t, c_t, m_a_t, m_i_t)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            logits_np = logits.squeeze(0).cpu().numpy()
            energy = float(-torch.logsumexp(logits, dim=-1).item())
            bio_prob = float(torch.sigmoid(bio_logit).item())
            fused_np = fused.squeeze(0).cpu().numpy().astype(np.float32)
            weights_np = w.squeeze(0).cpu().numpy().astype(np.float32)

            # Unimodal heads for cross-modal conflict detection
            audio_top, img_top = None, None
            audio_conf, img_conf = 0.0, 0.0
            if m_a_val > 0.5:
                h_a = self.net.audio_proj(a_t)
                a_probs = torch.softmax(self.net.audio_head(h_a), dim=-1).squeeze(0).cpu().numpy()
                audio_top = int(np.argmax(a_probs))
                audio_conf = float(a_probs[audio_top])
            if m_i_val > 0.5:
                h_i = self.net.img_proj(i_t)
                i_probs = torch.softmax(self.net.img_head(h_i), dim=-1).squeeze(0).cpu().numpy()
                img_top = int(np.argmax(i_probs))
                img_conf = float(i_probs[img_top])

        return {
            "probs": probs,
            "logits": logits_np,
            "energy": energy,
            "bio_prob": bio_prob,
            "fused": fused_np,
            "weights": weights_np,
            "audio_top": audio_top,
            "audio_conf": audio_conf,
            "img_top": img_top,
            "img_conf": img_conf,
        }

    def predict(
        self,
        audio_embeddings: Optional[List[Dict[str, Any]]] = None,
        image_embedding: Optional[np.ndarray] = None,
        season: Optional[str] = None,
        time_of_day: Optional[str] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        quality_score: float = 1.0,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        Run single- or multi-window inference and classify into exactly one of:
        KNOWN_SPECIES, UNKNOWN_SPECIES, AMBIGUOUS_CONFLICT, UNFAMILIAR_OBSERVATION,
        plus the independent is_noise (ENVIRONMENTAL_NOISE) flag.
        """
        if not audio_embeddings and image_embedding is None:
            raise ValueError("At least one of audio_embeddings or image_embedding must be provided.")

        c_vec, has_geo, has_time = build_context_vector(
            self.cfg, season=season, time_of_day=time_of_day, lat=lat, lon=lon
        )
        c_neutral, _, _ = build_context_vector(self.cfg)

        window_detections: List[Dict[str, Any]] = []
        fused_list: List[np.ndarray] = []
        probs_list: List[np.ndarray] = []
        energies: List[float] = []
        bio_probs: List[float] = []
        weights_list: List[np.ndarray] = []
        conflict_votes = 0

        if audio_embeddings:
            for idx, win in enumerate(audio_embeddings):
                emb = win["embedding"]
                out = self._forward_single(emb, image_embedding, c_vec)
                probs = out["probs"]
                top_idx = int(np.argmax(probs))
                top_conf = float(probs[top_idx])
                maha_w, _ = self._mahalanobis(out["fused"])

                win_cat = self._gate_category(
                    confidence=top_conf,
                    entropy=self._normalized_entropy(probs),
                    maha=maha_w,
                    energy=out["energy"],
                    has_conflict=(
                        out["audio_top"] is not None
                        and out["img_top"] is not None
                        and out["audio_top"] != out["img_top"]
                        and out["audio_conf"] >= 0.40
                        and out["img_conf"] >= 0.40
                    ),
                )
                if win_cat == "AMBIGUOUS_CONFLICT":
                    conflict_votes += 1

                win_tax = self._enrich_species(top_idx)
                window_detections.append(
                    {
                        "window_index": win.get("window_index", idx),
                        "start_sec": win.get("start_sec", 0.0),
                        "end_sec": win.get("end_sec", 5.0),
                        "top_species": self.id2species[top_idx],
                        "scientific_name": win_tax["scientific_name"],
                        "common_name": win_tax["common_name"],
                        "confidence": round(top_conf, 4),
                        "bio_signal_prob": round(out["bio_prob"], 4),
                        "mahalanobis_distance": round(maha_w, 4),
                        "energy_score": round(out["energy"], 4),
                        "category": win_cat,
                    }
                )
                fused_list.append(out["fused"])
                probs_list.append(probs)
                energies.append(out["energy"])
                bio_probs.append(out["bio_prob"])
                weights_list.append(out["weights"])

            # Aggregate across windows (weight by bio_signal_prob so silent windows don't wash out calls)
            agg_w = np.array([max(0.05, bp) for bp in bio_probs], dtype=np.float32)
            agg_w = agg_w / np.sum(agg_w)
            agg_probs = np.sum([p * w for p, w in zip(probs_list, agg_w)], axis=0)
            agg_fused = np.sum([f * w for f, w in zip(fused_list, agg_w)], axis=0).astype(np.float32)
            agg_energy = float(np.sum([e * w for e, w in zip(energies, agg_w)]))
            agg_bio_prob = float(np.max(bio_probs))  # Peak biological activity in recording
            agg_weights = np.sum([wt * w for wt, w in zip(weights_list, agg_w)], axis=0)
            rep_audio_emb = np.mean([w["embedding"] for w in audio_embeddings], axis=0).astype(np.float32)
        else:
            out = self._forward_single(None, image_embedding, c_vec)
            agg_probs = out["probs"]
            agg_fused = out["fused"]
            agg_energy = out["energy"]
            agg_bio_prob = out["bio_prob"]
            agg_weights = out["weights"]
            rep_audio_emb = None

        # Check cross-modal conflict on aggregated representation
        rep_out = self._forward_single(rep_audio_emb, image_embedding, c_vec)
        cross_modal_conflict = bool(
            rep_out["audio_top"] is not None
            and rep_out["img_top"] is not None
            and rep_out["audio_top"] != rep_out["img_top"]
            and rep_out["audio_conf"] >= 0.35
            and rep_out["img_conf"] >= 0.35
        )
        if conflict_votes > 0 and image_embedding is not None:
            cross_modal_conflict = True

        # Context prior delta (compare with neutral context)
        neutral_out = self._forward_single(rep_audio_emb, image_embedding, c_neutral)
        neutral_top_idx = int(np.argmax(neutral_out["probs"]))
        agg_top_idx = int(np.argmax(agg_probs))
        context_delta = round(float(agg_probs[agg_top_idx] - neutral_out["probs"][agg_top_idx]), 4)

        maha_dist, _ = self._mahalanobis(agg_fused)
        entropy_norm = self._normalized_entropy(agg_probs)
        confidence = float(agg_probs[agg_top_idx])
        is_noise = bool(agg_bio_prob < BIO_NOISE_THRESHOLD)

        category = self._gate_category(
            confidence=confidence,
            entropy=entropy_norm,
            maha=maha_dist,
            energy=agg_energy,
            has_conflict=cross_modal_conflict,
        )

        # Investigation priority (0..1)
        priority = self._compute_priority(
            category=category,
            is_noise=is_noise,
            bio_prob=agg_bio_prob,
            maha=maha_dist,
            entropy=entropy_norm,
            quality_score=quality_score,
        )

        # Top-k predictions enriched with taxonomy_map
        sorted_indices = np.argsort(-agg_probs)[: min(top_k, self.num_classes)]
        top_predictions = []
        for i in sorted_indices:
            cid = int(i)
            tax_info = self._enrich_species(cid)
            top_predictions.append(
                {
                    "species": self.id2species[cid],
                    "class_id": cid,
                    "probability": round(float(agg_probs[i]), 4),
                    **tax_info,
                }
            )

        modality_weights = {
            "audio": round(float(agg_weights[0]), 4),
            "image": round(float(agg_weights[1]), 4),
            "context": round(float(agg_weights[2]), 4),
        }

        return {
            "category": category,
            "is_noise": is_noise,
            "top_predictions": top_predictions,
            "window_detections": window_detections,
            "bio_signal_prob": round(agg_bio_prob, 4),
            "confidence": round(confidence, 4),
            "entropy": round(entropy_norm, 4),
            "mahalanobis_distance": round(maha_dist, 4),
            "maha_threshold": round(self.maha_thresh, 4),
            "unfamiliar_maha_threshold": round(self.unfamiliar_maha_thresh, 4),
            "energy_score": round(agg_energy, 4),
            "energy_threshold": round(self.eng_thresh, 4),
            "modality_weights": modality_weights,
            "cross_modal_conflict": cross_modal_conflict,
            "context_prior_delta": {
                "has_geo": has_geo,
                "has_time": has_time,
                "confidence_delta": context_delta,
                "top1_changed_by_context": bool(neutral_top_idx != agg_top_idx),
            },
            "investigation_priority": round(priority, 4),
            "fused_embedding": agg_fused.tolist(),
        }

    def _normalized_entropy(self, probs: np.ndarray) -> float:
        p = np.clip(probs, 1e-12, 1.0)
        h = float(-np.sum(p * np.log(p)))
        max_h = math.log(max(2, len(probs)))
        return float(np.clip(h / max_h, 0.0, 1.0))

    def _gate_category(
        self,
        confidence: float,
        entropy: float,
        maha: float,
        energy: float,
        has_conflict: bool,
    ) -> str:
        if has_conflict:
            return "AMBIGUOUS_CONFLICT"
        if maha > self.unfamiliar_maha_thresh:
            return "UNFAMILIAR_OBSERVATION"
        if maha > self.maha_thresh or energy > self.eng_thresh:
            return "UNKNOWN_SPECIES"
        if entropy > 0.72 or confidence < 0.55:
            return "AMBIGUOUS_CONFLICT"
        return "KNOWN_SPECIES"

    def _compute_priority(
        self,
        category: str,
        is_noise: bool,
        bio_prob: float,
        maha: float,
        entropy: float,
        quality_score: float,
    ) -> float:
        if is_noise:
            return float(np.clip(0.15 * quality_score + 0.10 * bio_prob, 0.0, 0.30))
        base = {
            "KNOWN_SPECIES": 0.15,
            "AMBIGUOUS_CONFLICT": 0.65,
            "UNKNOWN_SPECIES": 0.80,
            "UNFAMILIAR_OBSERVATION": 0.75,
        }.get(category, 0.5)
        maha_boost = float(np.clip((maha - self.maha_thresh) / max(1.0, self.unfamiliar_maha_thresh), 0.0, 0.15))
        score = base + maha_boost + 0.10 * entropy + 0.05 * quality_score - 0.10 * (1.0 - bio_prob)
        return float(np.clip(score, 0.0, 1.0))
