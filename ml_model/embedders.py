"""
Lazy-loaded frozen feature extractors for audio (AST) and image (BioCLIP).
Designed for 12 GB RAM CPU machines: loads on demand, never holds both
heavy backbones simultaneously unless explicitly requested.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image


class MultimodalEmbedder:
    """Lazy-loaded AST (audio) and BioCLIP (image) feature extractors."""

    def __init__(self, config_path: str | Path, device: Optional[str] = None, keep_both: bool = False):
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = json.load(f)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.keep_both = keep_both
        self.audio_backbone_id = self.cfg["audio_backbone"]
        self.image_backbone_id = self.cfg["image_backbone"]
        self.audio_dim = int(self.cfg["audio_dim"])
        self.img_dim = int(self.cfg["img_dim"])

        self._ast_extractor = None
        self._ast_model = None
        self._clip_model = None
        self._clip_preprocess = None

    def unload_audio(self) -> None:
        if self._ast_model is not None or self._ast_extractor is not None:
            self._ast_model = None
            self._ast_extractor = None
            gc.collect()
            if self.device == "cuda":
                torch.cuda.empty_cache()

    def unload_image(self) -> None:
        if self._clip_model is not None or self._clip_preprocess is not None:
            self._clip_model = None
            self._clip_preprocess = None
            gc.collect()
            if self.device == "cuda":
                torch.cuda.empty_cache()

    def unload_all(self) -> None:
        self.unload_audio()
        self.unload_image()

    def _ensure_audio(self) -> None:
        if not self.keep_both:
            self.unload_image()
        if self._ast_model is None:
            from transformers import ASTModel, AutoFeatureExtractor

            self._ast_extractor = AutoFeatureExtractor.from_pretrained(self.audio_backbone_id)
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self._ast_model = ASTModel.from_pretrained(
                self.audio_backbone_id, torch_dtype=dtype
            ).to(self.device)
            self._ast_model.eval()

    def _ensure_image(self) -> None:
        if not self.keep_both:
            self.unload_audio()
        if self._clip_model is None:
            import open_clip

            model, _, preprocess = open_clip.create_model_and_transforms(self.image_backbone_id)
            if self.device == "cuda":
                model = model.half()
            self._clip_model = model.to(self.device)
            self._clip_model.eval()
            self._clip_preprocess = preprocess

    def embed_audio(self, samples: np.ndarray, sr: int = 16000) -> np.ndarray:
        """Extract L2-normalized or raw 768-d AST pooled embedding from 1D float32 audio."""
        self._ensure_audio()
        inputs = self._ast_extractor(
            samples,
            sampling_rate=sr,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        if self.device == "cuda":
            inputs = {k: v.half() if v.is_floating_point() else v for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._ast_model(**inputs)
            # ASTModel pooler_output or mean over sequence
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                emb = outputs.pooler_output
            else:
                emb = outputs.last_hidden_state.mean(dim=1)
        vec = emb.squeeze(0).float().cpu().numpy().astype(np.float32)
        return vec

    def embed_image(self, pil_image: Image.Image) -> np.ndarray:
        """Extract 512-d BioCLIP image embedding from a PIL RGB image."""
        self._ensure_image()
        img_rgb = pil_image.convert("RGB")
        tensor = self._clip_preprocess(img_rgb).unsqueeze(0).to(self.device)
        if self.device == "cuda":
            tensor = tensor.half()

        with torch.no_grad():
            feat = self._clip_model.encode_image(tensor)
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        vec = feat.squeeze(0).float().cpu().numpy().astype(np.float32)
        return vec
