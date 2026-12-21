"""
Fast Phase 2 smoke test using purely synthetic numpy vectors.
No HuggingFace / AST / BioCLIP downloads, no umap/numba JIT hangs.
"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import sys
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_model.predictor import BeyondTheCanopyPredictor
from ml_model.clustering import cluster_research_embeddings


def main() -> None:
    print("[1/6] Loading model bundle...", flush=True)
    predictor = BeyondTheCanopyPredictor()
    print(f"[1/6] Loaded bundle (classes={predictor.num_classes}, device={predictor.device})", flush=True)

    rng = np.random.default_rng(42)
    a_emb = [{"window_index": 0, "start_sec": 0.0, "end_sec": 5.0, "embedding": rng.normal(0, 0.2, 768).astype(np.float32)}]
    i_emb = rng.normal(0, 0.2, 512).astype(np.float32)

    print("[2/6] Testing audio-only synthetic inference...", flush=True)
    r_audio = predictor.predict(audio_embeddings=a_emb)
    json.dumps(r_audio)
    print(f"[2/6] Audio-only OK -> {r_audio['category']} (is_noise={r_audio['is_noise']})", flush=True)

    print("[3/6] Testing image-only synthetic inference...", flush=True)
    r_img = predictor.predict(image_embedding=i_emb)
    json.dumps(r_img)
    print(f"[3/6] Image-only OK -> {r_img['category']} (is_noise={r_img['is_noise']})", flush=True)

    print("[4/6] Testing combined + context + low-quality inference...", flush=True)
    r_comb = predictor.predict(
        audio_embeddings=a_emb,
        image_embedding=i_emb,
        season="monsoon",
        time_of_day="night",
        lat=11.41,
        lon=76.69,
        quality_score=0.25,
    )
    json.dumps(r_comb)
    print(f"[4/6] Combined OK -> {r_comb['category']} (is_noise={r_comb['is_noise']})", flush=True)

    print("[5/6] Verifying all 4 open-set gate categories...", flush=True)
    assert predictor._gate_category(0.95, 0.1, 5.0, -5.0, False) == "KNOWN_SPECIES"
    assert predictor._gate_category(0.80, 0.3, predictor.maha_thresh + 1.0, -5.0, False) == "UNKNOWN_SPECIES"
    assert predictor._gate_category(0.80, 0.3, 5.0, predictor.eng_thresh + 1.0, False) == "UNKNOWN_SPECIES"
    assert predictor._gate_category(0.80, 0.3, 5.0, -5.0, True) == "AMBIGUOUS_CONFLICT"
    assert predictor._gate_category(0.40, 0.85, 5.0, -5.0, False) == "AMBIGUOUS_CONFLICT"
    assert predictor._gate_category(0.80, 0.3, predictor.unfamiliar_maha_thresh + 1.0, -5.0, False) == "UNFAMILIAR_OBSERVATION"
    print("[5/6] All 4 gate categories verified.", flush=True)

    print("[6/6] Testing HDBSCAN + PCA clustering on 20 synthetic vectors...", flush=True)
    samples = [
        {
            "id": f"s_{idx}",
            "embedding": (rng.normal(0.0 if idx < 10 else 3.0, 0.3, 256)).tolist(),
            "novelty_score": 12.5,
            "investigation_priority": 0.8,
            "bio_signal_prob": 0.85 if idx < 16 else 0.2,
            "quality_score": 0.9 if idx < 16 else 0.2,
            "is_noise": idx >= 16,
            "dominant_modality": "audio",
        }
        for idx in range(20)
    ]
    c_res = cluster_research_embeddings(samples, prefer_pca=True)
    assert c_res["method"] == "pca"
    assert len(c_res["points"]) == 20
    print(f"[6/6] Clustering OK -> method={c_res['method']}, clusters={len(c_res['clusters'])}", flush=True)
    print("PASS: Phase 2 smoke test completed.", flush=True)


if __name__ == "__main__":
    main()
