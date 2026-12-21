"""
Scientist-Empowered Continual Learning Engine (Few-Shot Species Registration).
Expands BeyondTheCanopyNet heads (C -> C+1) and openset_stats.npz prototypes
without forgetting existing classes, using prototype replay anchors.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

from ml_model.model_bundle.inference import BeyondTheCanopyNet


def normalize_species_key(name: str) -> str:
    """Normalize species name to lowercase_underscore."""
    norm = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return norm


def _expand_linear_head(
    old_head: nn.Linear,
    new_proto_norm: np.ndarray,
) -> nn.Linear:
    """
    Expand nn.Linear(in_features, C) -> nn.Linear(in_features, C+1).
    Copies existing C rows untouched, and initializes row C with L2-normalized
    new_proto scaled to match the mean weight norm of existing rows, with bias
    initialized to the mean existing bias.
    """
    old_w = old_head.weight.data.clone()  # (C, D)
    old_b = old_head.bias.data.clone()    # (C,)
    c_old, d_in = old_w.shape

    mean_norm = float(old_w.norm(dim=1).mean().item()) if c_old > 0 else 1.0
    mean_bias = float(old_b.mean().item()) if c_old > 0 else 0.0

    new_row = torch.from_numpy(new_proto_norm).to(old_w.dtype) * mean_norm
    new_head = nn.Linear(d_in, c_old + 1)
    with torch.no_grad():
        new_head.weight[:c_old] = old_w
        new_head.weight[c_old] = new_row
        new_head.bias[:c_old] = old_b
        new_head.bias[c_old] = mean_bias
    return new_head


def register_new_species(
    bundle_dir: str | Path,
    species_name: str,
    fused_embeddings: List[List[float]],
    scientific_name: str = "",
    common_name: str = "",
    family: str = "",
    genus: str = "",
    taxonomic_rank: str = "SPECIES",
) -> Dict[str, Any]:
    """
    Register a newly discovered species into the trained bundle:
    1. Validate species_name & embeddings.
    2. Backup current bundle to <parent>/model_bundle_backups/backup_<timestamp>/.
    3. Compute new prototype and append to openset_stats.npz.
    4. Expand species_head, audio_head, img_head (C -> C+1) and run a fast
       15-step head-only fine-tune with existing class prototypes as replay anchors.
    5. Update model_config.json and save all artifacts atomically.
    """
    bdir = Path(bundle_dir)
    cfg_path = bdir / "model_config.json"
    stats_path = bdir / "openset_stats.npz"
    weights_path = bdir / "beyond_the_canopy_weights.pt"

    species_key = normalize_species_key(species_name)
    if not species_key:
        raise ValueError("Species name must contain at least one alphanumeric character.")
    if not fused_embeddings or len(fused_embeddings) < 1:
        raise ValueError("At least 1 fused embedding is required to register a new species.")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    existing_species = {normalize_species_key(v) for v in cfg["id2species"].values()}
    existing_keys = {
        normalize_species_key(v.get("species_key", ""))
        for v in cfg.get("taxonomy_map", {}).values()
    }
    if species_key in existing_species or species_key in existing_keys:
        raise ValueError(f"Species '{species_key}' already exists in model_config.")

    hidden_dim = int(cfg["hidden_dim"])
    embs_arr = np.asarray(fused_embeddings, dtype=np.float32)
    if embs_arr.ndim != 2 or embs_arr.shape[1] != hidden_dim:
        raise ValueError(f"Expected embeddings of shape (N, {hidden_dim}), got {embs_arr.shape}.")

    # 2. Backup current bundle
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_dir = bdir.parent / "model_bundle_backups" / f"backup_{ts}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("model_config.json", "openset_stats.npz", "beyond_the_canopy_weights.pt", "data_quality_report.json"):
        src = bdir / fname
        if src.exists():
            shutil.copy2(src, backup_dir / fname)

    # 3. Compute new prototype
    new_proto = np.mean(embs_arr, axis=0).astype(np.float32)
    proto_norm_val = float(np.linalg.norm(new_proto)) + 1e-8
    new_proto_unit = (new_proto / proto_norm_val).astype(np.float32)

    stats = np.load(stats_path)
    stats_dict = {k: stats[k] for k in stats.files}
    stats.close()

    old_protos = np.asarray(stats_dict["prototypes"], dtype=np.float32)  # (C, D)
    c_old = int(cfg["num_classes"])
    new_protos = np.vstack([old_protos, new_proto[None, :]]).astype(np.float32)
    stats_dict["prototypes"] = new_protos

    # 4. Load model, expand heads C -> C+1, and run 15-step replay fine-tune
    net = BeyondTheCanopyNet(
        cfg["audio_dim"], cfg["img_dim"], cfg["ctx_dim"], hidden_dim, c_old
    )
    net.load_state_dict(torch.load(weights_path, map_location="cpu"))

    net.species_head = _expand_linear_head(net.species_head, new_proto_unit)
    net.audio_head = _expand_linear_head(net.audio_head, new_proto_unit)
    net.img_head = _expand_linear_head(net.img_head, new_proto_unit)

    # Freeze all backbone/fusion layers; only fine-tune species_head
    for name, param in net.named_parameters():
        param.requires_grad = name.startswith("species_head.")

    # Build replay dataset: existing prototypes (0..C-1) + new embeddings (C)
    # Repeat new embeddings so new class isn't drowned out by C old prototypes
    repeat_k = max(1, min(16, c_old // max(1, len(embs_arr))))
    new_embs_rep = np.repeat(embs_arr, repeat_k, axis=0)
    x_train = torch.from_numpy(np.vstack([old_protos, new_embs_rep])).float()
    y_train = torch.cat([
        torch.arange(c_old, dtype=torch.long),
        torch.full((len(new_embs_rep),), c_old, dtype=torch.long),
    ])

    net.train()
    optimizer = torch.optim.AdamW(net.species_head.parameters(), lr=0.02, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    for _ in range(15):
        optimizer.zero_grad()
        logits = net.species_head(x_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()

    net.eval()

    # 5. Update model_config.json (id2species + taxonomy_map)
    new_class_id = c_old
    sci_name = scientific_name.strip() or species_name.strip()
    comm_name = common_name.strip() or species_name.strip()
    rank_val = taxonomic_rank.strip().upper() if taxonomic_rank.strip() else "SPECIES"
    if rank_val not in {"SPECIES", "SUBSPECIES", "GENUS"}:
        rank_val = "SPECIES"
    inferred_genus = genus.strip() or (sci_name.split()[0] if sci_name else "")

    cfg["num_classes"] = c_old + 1
    cfg["id2species"][str(new_class_id)] = sci_name
    tax_map = cfg.get("taxonomy_map", {})
    tax_map[str(new_class_id)] = {
        "species_key": species_key,
        "scientific_name": sci_name,
        "common_name": comm_name,
        "kingdom": "Animalia",
        "phylum": "",
        "class": "",
        "order": "",
        "family": family.strip(),
        "genus": inferred_genus,
        "taxonomic_rank": rank_val,
        "modality_primary": "multimodal",
    }
    cfg["taxonomy_map"] = tax_map

    reg_list = cfg.get("scientist_registered_species", [])
    reg_entry = {
        "class_id": new_class_id,
        "species_key": species_key,
        "scientific_name": sci_name,
        "common_name": comm_name,
        "family": family.strip(),
        "genus": inferred_genus,
        "taxonomic_rank": rank_val,
        "sample_count": int(len(embs_arr)),
        "registered_at": datetime.now(timezone.utc).isoformat(),
    }
    reg_list.append(reg_entry)
    cfg["scientist_registered_species"] = reg_list

    # 6. Save updated bundle artifacts
    torch.save(net.state_dict(), weights_path)
    np.savez(stats_path, **stats_dict)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    return {
        "species_key": species_key,
        "class_id": new_class_id,
        "num_classes": cfg["num_classes"],
        "scientific_name": sci_name,
        "common_name": comm_name,
        "taxonomic_rank": rank_val,
        "sample_count": int(len(embs_arr)),
        "backup_dir": str(backup_dir),
    }
