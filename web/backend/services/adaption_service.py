"""
Adaption Labs Integration Service.
Configured strictly via web/backend/.env:
  - ADAPTION_API_KEY
  - ADAPTION_BASE_URL
  - ADAPTION_MODEL
  - ADAPTION_CHAT_URL
Never fabricates API keys or silently pretends an API call succeeded.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlparse

import httpx


def get_adaption_config() -> Dict[str, Any]:
    api_key = os.getenv("ADAPTION_API_KEY", "").strip()
    base_url = os.getenv("ADAPTION_BASE_URL", "https://api.prod.adaptionlabs.ai/api/v1").strip().rstrip("/")
    # If user configured the web UI URL (e.g. https://adaptionlabs.ai/app), route to the inference API host
    if base_url.endswith("/app") or "adaptationlabs.ai/app" in base_url or "adaptionlabs.ai/app" in base_url:
        base_url = "https://api.prod.adaptionlabs.ai/api/v1"
    model = os.getenv("ADAPTION_MODEL", "qwen3.5-397b").strip()
    chat_url = os.getenv("ADAPTION_CHAT_URL", "https://adaptationlabs.ai/app/chat").strip()
    return {
        "configured": bool(api_key),
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
        "chat_url": chat_url,
    }


def build_ecological_prompt(
    prediction: Dict[str, Any],
    observation: Dict[str, Any],
    gbif_summary: Dict[str, Any],
) -> str:
    top_preds = prediction.get("top_predictions", [])
    top_str = ", ".join(
        f"{p.get('scientific_name') or p['species']}"
        + (f" ({p['common_name']})" if p.get("common_name") else "")
        + f" [{p.get('taxonomic_rank', 'SPECIES')}: {p['probability']*100:.1f}%]"
        for p in top_preds[:3]
    )
    top0 = top_preds[0] if top_preds else {}
    top_sci = top0.get("scientific_name") or top0.get("species", "unknown")
    top_lineage = top0.get("lineage") or "N/A"
    mw = prediction.get("modality_weights", {})
    return (
        "You are an expert wildlife bioacoustics, camera-trap, and systematic taxonomy ecologist. "
        "Provide a concise 3-part scientific explanation for this observation:\n"
        "(a) Why the category was assigned (cite confidence, entropy, Mahalanobis distance vs threshold, Energy score, and modality weights).\n"
        "(b) Ecological & Exact Subspecies Plausibility: Evaluate binomial/trinomial subspecies plausibility given the predicted scientific_name "
        f"('{top_sci}') and location/season/time (e.g., if Panthera tigris is detected in India/Western Ghats, note the expected regional subspecies "
        "Panthera tigris tigris), while clearly distinguishing what the vision/audio model directly classified vs. the geographic subspecies inference, "
        "incorporating the GBIF occurrence check.\n"
        "(c) Recommended Human-in-the-Loop (HITL) action: Correct, Fix Label, or Not Possible -> Research Store.\n\n"
        f"Observation Title: {observation.get('title') or 'Untitled'}\n"
        f"Modalities Present: audio={observation.get('has_audio')}, image={observation.get('has_image')}\n"
        f"Context: country={observation.get('country') or 'unknown'}, lat={observation.get('lat')}, lon={observation.get('lon')}, "
        f"season={observation.get('season', 'unknown')}, time_of_day={observation.get('time_of_day', 'unknown')}\n"
        f"Assigned Category: {prediction.get('category')} | Environmental Noise Flag: {prediction.get('is_noise')}\n"
        f"Top Predictions: {top_str}\n"
        f"Top Taxonomic Lineage: {top_lineage}\n"
        f"Bio-Signal Prob: {prediction.get('bio_signal_prob')} | Confidence: {prediction.get('confidence')} | Entropy: {prediction.get('entropy')}\n"
        f"Mahalanobis Distance: {prediction.get('mahalanobis_distance')} (Known Thresh: {prediction.get('maha_threshold')}, "
        f"Unfamiliar Thresh: {prediction.get('unfamiliar_maha_threshold')})\n"
        f"Energy Score: {prediction.get('energy_score')} (Thresh: {prediction.get('energy_threshold')})\n"
        f"Modality Weights: audio={mw.get('audio')}, image={mw.get('image')}, context={mw.get('context')}\n"
        f"Cross-Modal Conflict: {prediction.get('cross_modal_conflict')}\n"
        f"GBIF Plausibility: {gbif_summary.get('status')} — {gbif_summary.get('message')}"
    )


def _deterministic_fallback_report(
    prediction: Dict[str, Any],
    observation: Dict[str, Any],
    gbif_summary: Dict[str, Any],
    reason: str,
) -> str:
    cat = prediction.get("category")
    is_noise = prediction.get("is_noise")
    top = prediction.get("top_predictions", [{}])[0]
    top_sp = top.get("species", "unknown")
    conf = prediction.get("confidence", 0.0)
    maha = prediction.get("mahalanobis_distance", 0.0)
    maha_t = prediction.get("maha_threshold", 0.0)
    unfam_t = prediction.get("unfamiliar_maha_thresh") or prediction.get("unfamiliar_maha_threshold", 0.0)
    eng = prediction.get("energy_score", 0.0)
    eng_t = prediction.get("energy_threshold", 0.0)
    bio_p = prediction.get("bio_signal_prob", 0.0)
    mw = prediction.get("modality_weights", {})

    if cat == "KNOWN_SPECIES":
        part_a = (
            f"Assigned KNOWN_SPECIES ({top_sp}) because calibrated confidence is {conf:.2f}, "
            f"Mahalanobis distance ({maha:.2f}) is within the known prototype threshold ({maha_t:.2f}), "
            f"and Energy score ({eng:.2f}) is below {eng_t:.2f}. "
            f"Modality weights: audio={mw.get('audio', 0):.2f}, image={mw.get('image', 0):.2f}, context={mw.get('context', 0):.2f}."
        )
        part_c = (
            "Recommended HITL Action: Verify spectrogram/image and click 'Correct' (or 'Fix Label' if misclassified) "
            "to promote into the DATA Store for retraining."
        )
    elif cat == "UNKNOWN_SPECIES":
        part_a = (
            f"Assigned UNKNOWN_SPECIES because OOD metrics exceeded known-class bounds "
            f"(Mahalanobis={maha:.2f} vs thresh={maha_t:.2f}, Energy={eng:.2f} vs thresh={eng_t:.2f}) "
            f"while maintaining biological signal probability {bio_p:.2f}."
        )
        part_c = (
            "Recommended HITL Action: If you recognize the species, use 'Fix Label' to add it to DATA Store; "
            "otherwise click 'Not Possible -> Send to Research' to queue for HDBSCAN clustering."
        )
    elif cat == "AMBIGUOUS_CONFLICT":
        part_a = (
            f"Assigned AMBIGUOUS_CONFLICT due to {'cross-modal disagreement between audio and image heads' if prediction.get('cross_modal_conflict') else 'high predictive entropy / low confidence'} "
            f"(conf={conf:.2f}, entropy={prediction.get('entropy', 0):.2f})."
        )
        part_c = (
            "Recommended HITL Action: Inspect both modalities (and multi-window audio detections) to resolve "
            "via 'Fix Label', or send to Research Store if unresolvable."
        )
    else:
        part_a = (
            f"Assigned UNFAMILIAR_OBSERVATION because Mahalanobis distance ({maha:.2f}) exceeded the extreme "
            f"unfamiliarity threshold ({unfam_t:.2f})."
        )
        part_c = (
            "Recommended HITL Action: Send to Research Store ('Not Possible -> Send to Research') to separate "
            "novel biological phenomena from sensor artefacts."
        )

    if is_noise:
        part_a += f" Note: ENVIRONMENTAL_NOISE flag is active (bio_signal_prob={bio_p:.2f} < 0.45)."

    part_b = (
        f"Location/Time Context: country={observation.get('country') or 'unspecified'}, "
        f"season={observation.get('season', 'unknown')}, time={observation.get('time_of_day', 'unknown')}. "
        f"GBIF Check: {gbif_summary.get('message', 'Not run.')}"
    )

    return (
        f"[Deterministic Fallback — {reason}]\n\n"
        f"(a) Category Rationale:\n{part_a}\n\n"
        f"(b) Ecological Plausibility:\n{part_b}\n\n"
        f"(c) Recommended HITL Action:\n{part_c}"
    )


def generate_ecological_report(
    prediction: Dict[str, Any],
    observation: Dict[str, Any],
    gbif_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Generate a 3-part scientific explanation via Adaption Labs API, or return a
    clearly labelled deterministic fallback + structured prompt for Adaption Chat.
    """
    cfg = get_adaption_config()
    prompt = build_ecological_prompt(prediction, observation, gbif_summary)

    if not cfg["configured"]:
        report = _deterministic_fallback_report(
            prediction, observation, gbif_summary, "ADAPTION_API_KEY not configured"
        )
        return {
            "report": report,
            "source": "deterministic_fallback",
            "prompt_payload": prompt,
            "chat_url": cfg["chat_url"],
            "model": cfg["model"],
        }

    # Attempt Adaption API (OpenAI-compatible chat completions endpoint)
    if cfg["base_url"].endswith("/v1"):
        endpoints = [f"{cfg['base_url']}/chat/completions"]
    else:
        endpoints = [
            f"{cfg['base_url']}/api/v1/chat/completions",
            f"{cfg['base_url']}/v1/chat/completions",
        ]
    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": "You are a concise conservation biology and bioacoustics AI assistant. Output a crisp 3-part scientific report."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 3500,
    }

    last_err = "Unknown error"
    for url in endpoints:
        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    msg = data.get("choices", [{}])[0].get("message", {})
                    content = (msg.get("content") or "").strip()
                    if content:
                        return {
                            "report": content,
                            "source": "adaption_api",
                            "prompt_payload": prompt,
                            "chat_url": cfg["chat_url"],
                            "model": cfg["model"],
                        }
                last_err = f"HTTP {resp.status_code}: {resp.text[:160]}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"

    report = _deterministic_fallback_report(
        prediction, observation, gbif_summary, f"Adaption API error ({last_err})"
    )
    return {
        "report": report,
        "source": "deterministic_fallback",
        "prompt_payload": prompt,
        "chat_url": cfg["chat_url"],
        "model": cfg["model"],
    }


def export_hitl_jsonl(entries: List[Dict[str, Any]], out_path: str | Path) -> Path:
    """Compile data_store rows into adaption_hitl_dataset.jsonl (prompt/completion format)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for row in entries:
            snap = row.get("explanation_snapshot") or {}
            prompt = (
                f"Classify biodiversity observation (original={row.get('original_category')}, "
                f"confidence={snap.get('confidence')}, maha={snap.get('mahalanobis_distance')}, "
                f"modality_weights={snap.get('modality_weights')})."
            )
            completion = json.dumps(
                {
                    "species_label": row.get("final_species_label"),
                    "human_verdict": row.get("human_verdict"),
                    "notes": row.get("reviewer_notes") or "",
                }
            )
            record = {"prompt": prompt, "completion": completion}
            f.write(json.dumps(record) + "\n")
    return out


def upload_hitl_jsonl(jsonl_path: str | Path) -> Dict[str, Any]:
    """
    Upload compiled JSONL to Adaption Labs using the 3-step Datasets API:
      1. POST /api/v1/datasets/upload/initiate
      2. PUT <presigned upload_url>
      3. POST /api/v1/datasets/upload/complete
    """
    cfg = get_adaption_config()
    p = Path(jsonl_path)
    if not p.exists():
        return {"uploaded": False, "reason": "Dataset file not found."}
    if not cfg["configured"]:
        return {
            "uploaded": False,
            "reason": "ADAPTION_API_KEY is not configured in web/backend/.env. Download the JSONL manually instead.",
            "chat_url": cfg["chat_url"],
        }

    api_v1_base = cfg["base_url"].rstrip("/")
    if not api_v1_base.endswith("/api/v1"):
        if api_v1_base.endswith("/v1"):
            api_v1_base = api_v1_base[:-3] + "/api/v1"
        else:
            api_v1_base = api_v1_base + "/api/v1"

    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
    }
    dataset_name = f"beyond-the-canopy-hitl-{int(os.path.getmtime(p))}"
    file_bytes = p.read_bytes()

    try:
        with httpx.Client(timeout=30.0) as client:
            # Step 1: Initiate upload
            init_resp = client.post(
                f"{api_v1_base}/datasets/upload/initiate",
                headers=headers,
                json={"name": dataset_name, "file_format": "jsonl"},
            )
            if init_resp.status_code not in (200, 201):
                return {
                    "uploaded": False,
                    "reason": f"Adaption initiate returned HTTP {init_resp.status_code}: {init_resp.text[:200]}",
                }
            init_data = init_resp.json()
            upload_url = init_data.get("upload_url") or init_data.get("url")
            s3_key = init_data.get("s3_key") or (urlparse(upload_url).path.lstrip("/") if upload_url else None)
            if not upload_url or not s3_key:
                return {
                    "uploaded": False,
                    "reason": f"Unexpected initiate response: {init_data}",
                }

            # Step 2: PUT file bytes to presigned S3 URL
            put_resp = client.put(
                upload_url,
                content=file_bytes,
                headers={"Content-Type": "application/jsonl"},
            )
            if put_resp.status_code not in (200, 201, 204):
                return {
                    "uploaded": False,
                    "reason": f"S3 upload PUT returned HTTP {put_resp.status_code}: {put_resp.text[:200]}",
                }

            # Step 3: Complete upload
            comp_resp = client.post(
                f"{api_v1_base}/datasets/upload/complete",
                headers=headers,
                json={
                    "s3_key": s3_key,
                    "name": dataset_name,
                    "file_format": "jsonl",
                    "file_size_bytes": len(file_bytes),
                },
            )
            if comp_resp.status_code in (200, 201, 202):
                return {"uploaded": True, "response": comp_resp.json()}
            return {
                "uploaded": False,
                "reason": f"Adaption complete returned HTTP {comp_resp.status_code}: {comp_resp.text[:200]}",
            }
    except Exception as exc:
        return {
            "uploaded": False,
            "reason": f"Adaption upload failed ({type(exc).__name__}: {exc})",
        }
