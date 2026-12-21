"""
GBIF Ecological Plausibility Helper.
Queries public GBIF REST API (https://api.gbif.org/v1/occurrence/search)
with a 4s timeout and in-memory cache when has_geo=True and a candidate species exists.
Gracefully degrades if offline or if coordinates are missing.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import httpx


GBIF_API_URL = "https://api.gbif.org/v1/occurrence/search"

# Map ESC-50 style dataset labels to taxonomic search terms for GBIF
SPECIES_TO_GBIF_QUERY: Dict[str, str] = {
    "esc_cat": "Felis catus",
    "esc_chirping_birds": "Aves",
    "esc_frog": "Anura",
    "esc_insects": "Insecta",
    "esc_rooster": "Gallus gallus",
    "esc_crickets": "Gryllidae",
    "esc_crow": "Corvus",
    "esc_dog": "Canis lupus familiaris",
}

_GBIF_CACHE: Dict[Tuple[str, float, float, str], Dict[str, Any]] = {}


def _resolve_taxon_query(species_label: str) -> str:
    if species_label in SPECIES_TO_GBIF_QUERY:
        return SPECIES_TO_GBIF_QUERY[species_label]
    if species_label.startswith("audio_"):
        esc_key = "esc_" + species_label[len("audio_"):]
        if esc_key in SPECIES_TO_GBIF_QUERY:
            return SPECIES_TO_GBIF_QUERY[esc_key]
    if not species_label.startswith(("esc_", "audio_")) and "_" not in species_label:
        return species_label.strip()
    cleaned = species_label.replace("esc_", "").replace("audio_", "").replace("_", " ").strip()
    return cleaned or species_label


def check_ecological_plausibility(
    species_label: Optional[str],
    lat: Optional[float],
    lon: Optional[float],
    country: Optional[str] = None,
    has_geo: bool = False,
) -> Dict[str, Any]:
    """
    Check whether `species_label` has recorded GBIF occurrences near `(lat, lon)`,
    or globally / by country when GPS coordinates are omitted.
    """
    if not species_label:
        return {
            "status": "no_data",
            "occurrence_count": None,
            "country_match": None,
            "query_taxon": None,
            "message": "No candidate species available for GBIF lookup.",
        }

    query_taxon = _resolve_taxon_query(species_label)
    country_norm = (country or "").strip().upper()

    if has_geo and lat is not None and lon is not None:
        lat_r = round(float(lat), 1)
        lon_r = round(float(lon), 1)
        cache_key = (query_taxon, lat_r, lon_r, country_norm)
        if cache_key in _GBIF_CACHE:
            return _GBIF_CACHE[cache_key]

        delta = 2.0  # ~220 km bounding box
        min_lat = max(-90.0, lat_r - delta)
        max_lat = min(90.0, lat_r + delta)
        min_lon = max(-180.0, lon_r - delta)
        max_lon = min(180.0, lon_r + delta)
        params: Dict[str, Any] = {
            "q": query_taxon,
            "decimalLatitude": f"{min_lat},{max_lat}",
            "decimalLongitude": f"{min_lon},{max_lon}",
            "limit": 5,
        }
        bbox = [min_lon, min_lat, max_lon, max_lat]
    else:
        lat_r, lon_r = None, None
        cache_key = (query_taxon, 999.0, 999.0, country_norm)
        if cache_key in _GBIF_CACHE:
            return _GBIF_CACHE[cache_key]
        params = {
            "q": query_taxon,
            "limit": 5,
        }
        bbox = None

    try:
        with httpx.Client(timeout=4.0) as client:
            resp = client.get(GBIF_API_URL, params=params)
            resp.raise_for_status()
            data = resp.json()

        count = int(data.get("count", 0))
        results = data.get("results", [])
        countries_found = sorted({
            str(r.get("country", "")).strip()
            for r in results
            if r.get("country")
        })
        countries_upper = {c.upper() for c in countries_found}
        country_match = (country_norm in countries_upper) if (country_norm and countries_upper) else None

        if has_geo and lat_r is not None and lon_r is not None:
            if count > 0:
                status = "plausible"
                msg = f"GBIF lists {count:,} occurrence(s) of '{query_taxon}' within ±2° of ({lat_r}, {lon_r})."
            else:
                status = "unusual_range"
                msg = f"0 GBIF occurrences of '{query_taxon}' found within ±2° of ({lat_r}, {lon_r}); flagged as unusual range."
        else:
            sample_countries = ", ".join(countries_found[:3]) if countries_found else "global records"
            if count > 0:
                status = "plausible"
                msg = (
                    f"GBIF lists {count:,} global occurrence(s) for '{query_taxon}' "
                    f"(e.g. {sample_countries}; provide lat/lon for local range check)."
                )
            else:
                status = "no_data"
                msg = f"No GBIF global occurrence records found for '{query_taxon}'."

        out = {
            "status": status,
            "occurrence_count": count,
            "country_match": country_match,
            "query_taxon": query_taxon,
            "bbox": bbox,
            "message": msg,
        }
        _GBIF_CACHE[cache_key] = out
        return out
    except Exception as exc:
        return {
            "status": "offline",
            "occurrence_count": None,
            "country_match": None,
            "query_taxon": query_taxon,
            "message": f"GBIF lookup unavailable ({type(exc).__name__}); degraded gracefully.",
        }
