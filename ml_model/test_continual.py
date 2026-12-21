"""
Fast unit test for Scientist Continual Learning (register_new_species).
Clones ml_model/model_bundle/ to a temp directory so the real bundle is untouched.
"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_model.continual_learning import register_new_species
from ml_model.predictor import BeyondTheCanopyPredictor


def main() -> None:
    src_bundle = ROOT_DIR / "ml_model" / "model_bundle"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_bundle = Path(tmp) / "model_bundle"
        shutil.copytree(src_bundle, tmp_bundle)

        pred_before = BeyondTheCanopyPredictor(tmp_bundle)
        c_before = pred_before.num_classes
        print(f"[1/4] Cloned v2 bundle: num_classes={c_before}", flush=True)

        # Check old prototype predictions before update
        proto_0 = torch.from_numpy(pred_before.prototypes[0]).unsqueeze(0)
        proto_10 = torch.from_numpy(pred_before.prototypes[10]).unsqueeze(0)
        with torch.no_grad():
            old_top_0 = int(torch.argmax(pred_before.net.species_head(proto_0), dim=-1).item())
            old_top_10 = int(torch.argmax(pred_before.net.species_head(proto_10), dim=-1).item())

        # Create 3 synthetic 256-d embeddings for a novel species
        rng = np.random.default_rng(123)
        base_dir = rng.normal(0, 0.4, 256).astype(np.float32)
        embs = [(base_dir + rng.normal(0, 0.03, 256)).astype(np.float32).tolist() for _ in range(3)]

        print("[2/4] Registering 'Nilgiri Pipit' via register_new_species...", flush=True)
        res = register_new_species(
            tmp_bundle,
            species_name="Nilgiri Pipit",
            fused_embeddings=embs,
            scientific_name="Anthus nilghiriensis",
            common_name="Nilgiri Pipit",
            family="Motacillidae",
            genus="Anthus",
            taxonomic_rank="SPECIES",
        )
        assert res["num_classes"] == c_before + 1
        assert res["species_key"] == "nilgiri_pipit"
        print(f"[2/4] Registered -> class_id={res['class_id']}, num_classes={res['num_classes']}", flush=True)

        print("[3/4] Hot-reloading predictor and verifying old classes preserved...", flush=True)
        pred_after = BeyondTheCanopyPredictor(tmp_bundle)
        assert pred_after.num_classes == c_before + 1
        assert pred_after.id2species[res["class_id"]] == "Anthus nilghiriensis"
        tax_meta = pred_after._enrich_species(res["class_id"])
        assert tax_meta["scientific_name"] == "Anthus nilghiriensis"
        assert tax_meta["family"] == "Motacillidae"
        assert tax_meta["taxonomic_rank"] == "SPECIES"

        with torch.no_grad():
            new_top_0 = int(torch.argmax(pred_after.net.species_head(proto_0), dim=-1).item())
            new_top_10 = int(torch.argmax(pred_after.net.species_head(proto_10), dim=-1).item())
        assert new_top_0 == old_top_0, f"Class 0 drifted: {old_top_0} -> {new_top_0}"
        assert new_top_10 == old_top_10, f"Class 10 drifted: {old_top_10} -> {new_top_10}"
        print("[3/4] Old class predictions preserved.", flush=True)

        print("[4/4] Verifying nearby query predicts 'nilgiri_pipit' as KNOWN_SPECIES...", flush=True)
        nearby = np.asarray(embs[0], dtype=np.float32)
        maha_dist, min_idx = pred_after._mahalanobis(nearby)
        with torch.no_grad():
            logits = pred_after.net.species_head(torch.from_numpy(nearby).unsqueeze(0))
            probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
            pred_cid = int(np.argmax(probs))
            conf = float(probs[pred_cid])
            energy = float(-torch.logsumexp(logits, dim=-1).item())
        cat = pred_after._gate_category(conf, 0.1, maha_dist, min(energy, pred_after.eng_thresh - 1.0), False)
        assert pred_cid == res["class_id"], f"Expected {res['class_id']}, got {pred_cid}"
        assert min_idx == res["class_id"]
        assert maha_dist <= pred_after.maha_thresh, f"Maha {maha_dist} > {pred_after.maha_thresh}"
        assert cat == "KNOWN_SPECIES", f"Expected KNOWN_SPECIES, got {cat}"
        print(f"[4/4] Nearby query -> {pred_after.id2species[pred_cid]} (conf={conf:.3f}, maha={maha_dist:.3f}, cat={cat})", flush=True)
        print("PASS: Continual learning test completed.", flush=True)


if __name__ == "__main__":
    main()
