"""
Part 5 Verification Test: End-to-End Offline FastAPI /api/ghost/* Endpoints.
"""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "web" / "backend"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
import main as backend_main


def main() -> None:
    # Use TestClient without triggering Neon network call during offline test
    client = TestClient(backend_main.app)

    print("[1/6] Checking existing GET /api/health (v3-scientific-taxonomy)...", flush=True)
    h = client.get("/api/health")
    assert h.status_code == 200, h.text
    assert h.json()["active_class_count"] == 83
    print("[1/6] /api/health OK:", h.json(), flush=True)

    print("[2/6] Checking GET /api/ghost/summary...", flush=True)
    s = client.get("/api/ghost/summary")
    assert s.status_code == 200, s.text
    s_json = s.json()
    json.dumps(s_json)
    assert s_json["offline_ready"] is True
    print("[2/6] /api/ghost/summary OK", flush=True)

    print("[3/6] Checking GET /api/ghost/posteriors?split=BLIND...", flush=True)
    p = client.get("/api/ghost/posteriors?split=BLIND")
    assert p.status_code == 200, p.text
    p_json = p.json()
    assert p_json["total"] == 2400
    assert all(row["occupied_true"] is None for row in p_json["items"])
    print("[3/6] /api/ghost/posteriors OK (2400 BLIND rows, occupied_true=null)", flush=True)

    print("[4/6] Checking GET /api/ghost/trajectories?split=BLIND...", flush=True)
    t = client.get("/api/ghost/trajectories?split=BLIND&limit=600")
    assert t.status_code == 200, t.text
    assert t.json()["total"] == 600
    print("[4/6] /api/ghost/trajectories OK (600 BLIND trajectories)", flush=True)

    print("[5/6] Checking POST /api/ghost/optimize for B=30 and B=20...", flush=True)
    o30 = client.post("/api/ghost/optimize", json={"budget": 30, "min_per_region": 2, "pool": "BLIND"})
    assert o30.status_code == 200, o30.text
    d30 = o30.json()
    assert d30["total_cost"] <= 30
    assert all(d30["region_counts"][r] >= 2 for r in ("CENTRAL", "NORTH", "SOUTH"))

    o20 = client.post("/api/ghost/optimize", json={"budget": 20, "min_per_region": 2, "pool": "BLIND"})
    assert o20.status_code == 200, o20.text
    d20 = o20.json()
    assert d20["total_cost"] <= 20
    assert all(d20["region_counts"][r] >= 2 for r in ("CENTRAL", "NORTH", "SOUTH"))
    print(f"[5/6] /api/ghost/optimize OK (B=30 -> cost={d30['total_cost']}, B=20 -> cost={d20['total_cost']})", flush=True)

    print("[6/7] Checking POST /api/ghost/field-audit-update...", flush=True)
    top_site = d30["selected_sites"][0]
    top_sp = top_site["target_species"][0]["species_id"]
    fa = client.post(
        "/api/ghost/field-audit-update",
        json={
            "site_id": top_site["site_id"],
            "species_id": top_sp,
            "detected": True,
            "model_score": 0.91,
            "modality": "audio",
            "firmware": "F1",
            "active_minutes": 180,
        },
    )
    assert fa.status_code == 200, fa.text
    fa_j = fa.json()
    assert 0.0 < fa_j["updated_p_w3"] < 1.0
    assert fa_j["delta_llr"] > 0.0
    print(f"[6/7] /api/ghost/field-audit-update OK ({top_site['site_id']} {top_sp}: {fa_j['prior_p_w3']} -> {fa_j['updated_p_w3']})", flush=True)

    print("[7/7] Checking all 4 /api/ghost/export/* endpoints...", flush=True)
    for art in ("blind_posteriors_csv", "blind_trends_csv", "blind_field_plan_csv", "full_audit_json"):
        r = client.get(f"/api/ghost/export/{art}")
        assert r.status_code == 200, f"{art}: {r.status_code}"
        assert len(r.content) > 100, f"{art}: empty content"
    print("[7/7] All 4 export endpoints OK", flush=True)

    print("\nPASS: Part 5 Ghost Population API & exports verified.", flush=True)


if __name__ == "__main__":
    main()
