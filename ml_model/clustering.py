"""
HDBSCAN clustering + 2D UMAP projection (with automatic PCA fallback when
sample count < 10) over unlabelled/research embeddings, separating biological
clusters from low-quality artefacts.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.decomposition import PCA


def cluster_research_embeddings(
    samples: List[Dict[str, Any]],
    prefer_pca: bool = False,
) -> Dict[str, Any]:
    """
    Input `samples`: list of dicts with keys:
      - id: str
      - embedding: List[float] (256-d fused embedding)
      - novelty_score: float
      - investigation_priority: float
      - bio_signal_prob: float
      - quality_score: float
      - is_noise: bool
      - dominant_modality: str ('audio' | 'image' | 'multimodal')

    Returns:
      - points: list of dicts with id, cluster_id, cluster_x, cluster_y, is_likely_artefact
      - clusters: list of cluster summaries (cluster_id, label, sample_count, avg_novelty,
                  avg_priority, dominant_modality, is_artefact_cluster, centroid)
      - method: 'umap' | 'pca' | 'trivial'
    """
    n = len(samples)
    if n == 0:
        return {"points": [], "clusters": [], "method": "trivial"}

    X = np.array([s["embedding"] for s in samples], dtype=np.float32)

    # 2D projection: UMAP when n >= 15 (and not prefer_pca), automatic PCA fallback when n < 15
    method = "pca"
    if n == 1:
        coords = np.zeros((1, 2), dtype=np.float32)
        method = "trivial"
    elif n < 15 or prefer_pca:
        n_comp = min(2, X.shape[1], n)
        pca = PCA(n_components=n_comp, random_state=42)
        proj = pca.fit_transform(X)
        if proj.shape[1] == 1:
            proj = np.hstack([proj, np.zeros((n, 1), dtype=np.float32)])
        coords = proj.astype(np.float32)
        method = "pca"
    else:
        try:
            import umap

            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=min(15, n - 1),
                min_dist=0.15,
                metric="cosine",
                random_state=42,
            )
            coords = reducer.fit_transform(X).astype(np.float32)
            method = "umap"
        except Exception:
            pca = PCA(n_components=2, random_state=42)
            coords = pca.fit_transform(X).astype(np.float32)
            method = "pca"

    # HDBSCAN clustering
    if n < 3:
        labels = np.array([-1] * n, dtype=int)
    else:
        try:
            import hdbscan

            min_cs = 2 if n < 8 else max(3, min(5, n // 4))
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=min_cs,
                min_samples=1 if n < 8 else 2,
                metric="euclidean",
            )
            labels = clusterer.fit_predict(X)
        except Exception:
            labels = np.array([-1] * n, dtype=int)

    points: List[Dict[str, Any]] = []
    for i, s in enumerate(samples):
        is_artefact = bool(
            s.get("is_noise", False)
            or float(s.get("bio_signal_prob", 1.0)) < 0.45
            or float(s.get("quality_score", 1.0)) < 0.35
        )
        points.append(
            {
                "id": s["id"],
                "cluster_id": int(labels[i]),
                "cluster_x": round(float(coords[i, 0]), 4),
                "cluster_y": round(float(coords[i, 1]), 4),
                "is_likely_artefact": is_artefact,
            }
        )

    # Summarize clusters
    unique_cids = sorted(set(int(c) for c in labels))
    clusters: List[Dict[str, Any]] = []
    for cid in unique_cids:
        idxs = [i for i, p in enumerate(points) if p["cluster_id"] == cid]
        c_samples = [samples[i] for i in idxs]
        c_points = [points[i] for i in idxs]
        artefact_ratio = sum(1 for p in c_points if p["is_likely_artefact"]) / max(1, len(c_points))
        is_artefact_cluster = bool(artefact_ratio >= 0.6)

        mod_counts: Dict[str, int] = {}
        for s in c_samples:
            m = s.get("dominant_modality", "audio")
            mod_counts[m] = mod_counts.get(m, 0) + 1
        dom_mod = max(mod_counts, key=mod_counts.get) if mod_counts else "audio"

        centroid = np.mean(X[idxs], axis=0).tolist()
        if cid == -1:
            label = "Unclustered Outliers / Artefacts" if is_artefact_cluster else "Unclustered Novel Outliers"
        elif is_artefact_cluster:
            label = f"Artefact Cluster #{cid}"
        else:
            label = f"Novel Bio-Cluster #{cid}"

        clusters.append(
            {
                "cluster_id": cid,
                "label": label,
                "sample_count": len(idxs),
                "avg_novelty": round(float(np.mean([s.get("novelty_score", 0.0) for s in c_samples])), 4),
                "avg_priority": round(float(np.mean([s.get("investigation_priority", 0.0) for s in c_samples])), 4),
                "dominant_modality": dom_mod,
                "is_artefact_cluster": is_artefact_cluster,
                "centroid": centroid,
            }
        )

    return {
        "points": points,
        "clusters": clusters,
        "method": method,
    }
