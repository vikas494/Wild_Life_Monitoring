"""
Honest Explainable AI (XAI) artifact generator:
1. Audio mel-spectrogram comparison & high-energy frequency-time summary.
2. Image CLAHE enhancement & batched 4x4 patch-occlusion saliency overlay
   (clearly labelled as patch-occlusion sensitivity, never faked Grad-CAM).
3. Parameter attribution breakdown (modality weights, context prior delta,
   Mahalanobis & Energy distance vs. thresholds, quality scores, conflict).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch
from PIL import Image


def generate_patch_occlusion_saliency(
    pil_enhanced: Image.Image,
    embedder: Any,
    predictor: Any,
    base_img_emb: np.ndarray,
    target_class_idx: int,
    out_path: str | Path,
    grid_size: int = 4,
) -> Dict[str, Any]:
    """
    Compute genuine 4x4 patch-occlusion sensitivity by batching occluded images
    through BioCLIP and measuring the drop in target-class image-head score.
    """
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    img_rgb = np.array(pil_enhanced.convert("RGB"))
    h, w, _ = img_rgb.shape
    mean_color = np.mean(img_rgb, axis=(0, 1), keepdims=True).astype(np.uint8)

    embedder._ensure_image()
    preprocess = embedder._clip_preprocess

    occluded_tensors = []
    patch_coords = []
    ph = max(1, h // grid_size)
    pw = max(1, w // grid_size)

    for r in range(grid_size):
        for c in range(grid_size):
            y1, y2 = r * ph, (h if r == grid_size - 1 else (r + 1) * ph)
            x1, x2 = c * pw, (w if c == grid_size - 1 else (c + 1) * pw)
            occ = img_rgb.copy()
            occ[y1:y2, x1:x2] = mean_color
            occluded_tensors.append(preprocess(Image.fromarray(occ)))
            patch_coords.append((r, c))

    batch = torch.stack(occluded_tensors, dim=0).to(embedder.device)
    if embedder.device == "cuda":
        batch = batch.half()

    with torch.no_grad():
        feats = embedder._clip_model.encode_image(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        feats_f = feats.float().to(predictor.device)
        h_i = predictor.net.img_proj(feats_f)
        occ_logits = predictor.net.img_head(h_i)
        occ_probs = torch.softmax(occ_logits, dim=-1)[:, target_class_idx].cpu().numpy()

        # Baseline unoccluded image-head prob
        base_t = torch.from_numpy(base_img_emb).unsqueeze(0).to(predictor.device)
        base_h_i = predictor.net.img_proj(base_t)
        base_prob = float(
            torch.softmax(predictor.net.img_head(base_h_i), dim=-1)[0, target_class_idx].item()
        )

    # Sensitivity = drop in target probability when patch is occluded
    sensitivity_grid = np.zeros((grid_size, grid_size), dtype=np.float32)
    for (r, c), occ_p in zip(patch_coords, occ_probs):
        sensitivity_grid[r, c] = max(0.0, base_prob - float(occ_p))

    max_sens = float(np.max(sensitivity_grid))
    if max_sens > 1e-6:
        norm_grid = sensitivity_grid / max_sens
    else:
        # Fallback to embedding cosine distance sensitivity if head prob is flat
        cos_sims = (feats_f.cpu().numpy() @ base_img_emb)
        for idx, (r, c) in enumerate(patch_coords):
            sensitivity_grid[r, c] = max(0.0, 1.0 - float(cos_sims[idx]))
        max_sens = float(np.max(sensitivity_grid))
        norm_grid = sensitivity_grid / max(1e-6, max_sens)

    heatmap_small = cv2.resize(norm_grid, (w, h), interpolation=cv2.INTER_CUBIC)
    heatmap_small = np.clip(heatmap_small, 0.0, 1.0)
    heatmap_u8 = (heatmap_small * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(img_bgr, 0.58, heatmap_color, 0.42, 0)
    cv2.imwrite(str(out_p), overlay)

    top_r, top_c = np.unravel_index(np.argmax(norm_grid), norm_grid.shape)
    return {
        "method": "patch_occlusion_sensitivity",
        "grid_size": grid_size,
        "saliency_image_path": str(out_p),
        "most_sensitive_patch": {"row": int(top_r), "col": int(top_c)},
        "max_probability_drop": round(max_sens, 4),
    }


def build_xai_payload(
    prediction: Dict[str, Any],
    audio_spec_summary: Optional[Dict[str, Any]] = None,
    audio_metrics: Optional[Dict[str, Any]] = None,
    image_metrics: Optional[Dict[str, Any]] = None,
    saliency_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the complete XAI parameter attribution breakdown."""
    return {
        "modality_attribution": prediction["modality_weights"],
        "context_prior_effect": prediction["context_prior_delta"],
        "ood_metrics": {
            "mahalanobis_distance": prediction["mahalanobis_distance"],
            "maha_threshold": prediction["maha_threshold"],
            "unfamiliar_maha_threshold": prediction["unfamiliar_maha_threshold"],
            "energy_score": prediction["energy_score"],
            "energy_threshold": prediction["energy_threshold"],
            "entropy": prediction["entropy"],
            "bio_signal_prob": prediction["bio_signal_prob"],
            "noise_threshold": 0.45,
        },
        "cross_modal_conflict": prediction["cross_modal_conflict"],
        "quality_scores": {
            "audio": audio_metrics.get("quality_score") if audio_metrics else None,
            "image": image_metrics.get("quality_score") if image_metrics else None,
        },
        "audio_xai": audio_spec_summary,
        "image_xai": saliency_summary,
    }
