# Beyond the Canopy — Multimodal Biodiversity Discovery & Ghost Population Intelligence

**Ooty Hacks 2026 — Mission 02 + 12th-Hour Bonus Mission ("The Ghost Population")**

---

## 1. Executive Summary

**Beyond the Canopy** is an end-to-end, uncertainty-aware ecological AI platform uniting two tightly coupled conservation missions:

1. **Mission 02 — Multimodal Open-Set Wildlife Recognition & Continual Learning (`v3-scientific-taxonomy`):**
   - Processes bioacoustic recordings (band-pass 100–7500 Hz, conservative `noisereduce`, 5 s sliding windows) via **AST** (`768`-d) and camera-trap imagery (CLAHE enhancement, 4×4 patch-occlusion saliency) via **BioCLIP** (`512`-d) fused with optional spatial/temporal context (`17`-d) inside `BeyondTheCanopyNet`.
   - Enforces a 4-category open-set decision gate (`KNOWN_SPECIES`, `UNKNOWN_SPECIES`, `AMBIGUOUS_CONFLICT`, `UNFAMILIAR_OBSERVATION`) plus independent `ENVIRONMENTAL_NOISE` rejection (`bio_signal_prob < 0.45`), backed by **7-level scientific taxonomy**, **GBIF geographic plausibility**, **Adaption Labs ecological reports**, **HDBSCAN + UMAP/PCA clustering**, and **live scientist few-shot species registration** (`C → C+1` head expansion with prototype replay).

2. **12th-Hour Bonus Mission — "The Ghost Population" (100% Offline Sampling-Bias Correction & MILP Field Dispatch):**
   - Resolves 743+ false orphan joins, duplicates, corrupt strings, out-of-range indices, and 443 zero-minute sensor outages (`LLR = 0.0`) across 120 sites × 10 species × 4 waves (`5,760` unique surveys) with strict zero-leakage `CAL` (60 sites) vs. `BLIND` (60 sites) isolation.
   - Fits a **5-Fold `GroupKFold` Ecological-Physics Generative Royle-Link Dynamic Occupancy HMM** (`ROC-AUC = 0.9783`, `Brier = 0.0561`, `Log-Loss = 0.1864`, `10-bin ECE = 0.0126`), decomposes `CENTRAL` genuine decline vs. `NORTH` ghost populations vs. `SOUTH` Firmware `F2` phantom booms (`Extinction ROC-AUC = 0.9516`, `Regional Trend MAE = 0.0109`), and solves an **Exact 0-1 HiGHS MILP** (`budget <= 30`, `>= 2` sites/region) achieving **`+111.85%` VoI gain over random** (`10.5937` vs `5.0007`).
   - Closes the loop back to Mission 02 via `POST /api/ghost/field-audit-update`, allowing rangers/judges to feed live `BeyondTheCanopyNet v3` detections directly into a calibrated Royle-Link Bayesian posterior update.

---

## 2. System Architecture

```mermaid
flowchart LR
    A["Audio & Camera-Trap Upload"] --> B["Preprocessing: Band-Pass + CLAHE + Dedup"]
    B --> C["AST + BioCLIP + Context Gate (BeyondTheCanopyNet v3)"]
    C --> D["Open-Set Gate: Mahalanobis + Energy + Entropy"]
    D --> E["XAI + GBIF Plausibility + Adaption Labs"]
    E --> F{"HITL Review"}
    F -->|"Correct / Fix"| G["DATA Store & Adaption JSONL"]
    F -->|"Not Possible"| H["RESEARCH Store & HDBSCAN Clusters"]
    H -->|"Teach Model"| I["Continual Learning C -> C+1"]
    C -->|"Field Audit Bridge"| J["Royle-Link Posterior Update"]
    K["6 Campaign CSVs (100% Offline)"] --> L["Hygiene & CAL/BLIND Isolation"]
    L --> M["Generative Royle-Link Dynamic HMM"]
    M --> N["Trend Decomposition & VoI Scoring"]
    N --> O["Exact 0-1 HiGHS MILP Field Planner"]
    O --> J
```

---

## 3. Requirement-to-Code Traceability Matrix

| Requirement | Implementation Path | API Endpoint / CLI | Verified Metric / Behavior |
| :--- | :--- | :--- | :--- |
| Multimodal Preprocessing & Dedup | `ml_model/preprocessing.py` | `POST /api/analyze` | 100–7500 Hz, CLAHE, SHA-256 + pHash, 5 s windows |
| Lazy AST & BioCLIP Embedders | `ml_model/embedders.py` | In-process FastAPI | CPU-safe `unload_all()` RAM guard |
| 4-Category Open-Set Gate + Noise | `ml_model/predictor.py` | `POST /api/analyze` | Mahalanobis + Energy + Cross-Modal Conflict + `bio < 0.45` |
| 7-Level Scientific Taxonomy (`v3`) | `ml_model/model_bundle/model_config.json`, `ml_model/predictor.py` | `GET /api/model-info` | `83` classes with `taxonomy_map` & lineage breadcrumbs |
| Few-Shot Species Registration | `ml_model/continual_learning.py` | `POST /api/research/register-species` | `83 → 84` classes (`conf=1.000`, `maha=1.894`, `KNOWN_SPECIES`) |
| Honest XAI & Saliency | `ml_model/xai.py` | `POST /api/analyze` | 4×4 patch-occlusion sensitivity + raw/denoised mel specs |
| HDBSCAN + UMAP/PCA Clustering | `ml_model/clustering.py` | `POST /api/clusters/recompute` | Separates biological clusters vs. sensor artefacts |
| GBIF & Adaption Labs Integration | `web/backend/services/ecological_service.py`, `adaption_service.py` | `POST /api/analyze`, `POST /api/adaption/upload` | Exact `scientific_name` lookup + 3-part report + JSONL upload |
| **Ghost Population Data Hygiene** | `ml_model/ghost_population/hygiene.py` | `GET /api/ghost/summary` | `0` orphans, `5,760` surveys, `443` outages (`LLR = 0.0`), `60 CAL / 60 BLIND` |
| **Generative Royle-Link Dynamic HMM** | `ml_model/ghost_population/occupancy_model.py` | `GET /api/ghost/posteriors` | Strict OOF `AUC = 0.9783`, `Brier = 0.0561`, `ECE = 0.0126` |
| **Trend Decomposition & VoI** | `ml_model/ghost_population/trend_decomposition.py` | `GET /api/ghost/trajectories` | `Extinction AUC = 0.9516`, `Trend MAE = 0.0109` |
| **Exact 0-1 HiGHS MILP Planner** | `ml_model/ghost_population/site_optimizer.py` | `POST /api/ghost/optimize` | `20` BLIND sites, `30/30` budget, `C:4 N:8 S:8`, `VoI = 10.5937` |
| **Closed-Loop Field Audit Bridge** | `web/backend/routers/ghost_population.py` | `POST /api/ghost/field-audit-update` | Exact CAL-fitted Royle-Link `prior_p_w3 → updated_p_w3` |
| **1-Command Offline Evaluator** | `run_all_offline.py` | `python run_all_offline.py` | Generates `submission_outputs/` in `~8.7s` 100% offline |
| **Static Integrity & Self-Audit** | `verify_submission_integrity.py` | `python verify_submission_integrity.py` | AST check, secret scan, `.gitignore`, 7 test suites, `npm run build` |

---

## 4. Judge Setup & Running Instructions

### Prerequisites
- **Python 3.11 or 3.12** (`pip` + `venv`)
- **Node.js 18+ / 20+** (`npm`)
- **Hardware:** ~12 GB RAM; runs cleanly on CPU (automatically uses CUDA if a GPU is available)
- **Zero Mandatory Cloud Keys:** **Phase 2 (Ghost Population Lab + CLI)** runs **100% offline**. If `DATABASE_URL` or `ADAPTION_API_KEY` are omitted, the backend cleanly falls back to local SQLite (`local_dev.db`) and a deterministic scientific fallback report.

---

### Step 1 — First-Time Environment Setup

**Windows (PowerShell):**
```powershell
# 1. Create virtual environment & install Python ML + Backend dependencies
python -m venv web\backend\.venv
.\web\backend\.venv\Scripts\python.exe -m pip install --upgrade pip
.\web\backend\.venv\Scripts\python.exe -m pip install -r ml_model\requirements.txt -r requirements.txt

# 2. Install Frontend dependencies
cd web\frontend
npm install
cd ..\..

# 3. Configure backend environment (all external keys optional)
Copy-Item web\backend\.env.example web\backend\.env
```

**macOS / Linux (Bash):**
```bash
# 1. Create virtual environment & install Python ML + Backend dependencies
python3 -m venv web/backend/.venv
./web/backend/.venv/bin/python -m pip install --upgrade pip
./web/backend/.venv/bin/python -m pip install -r ml_model/requirements.txt -r requirements.txt

# 2. Install Frontend dependencies
cd web/frontend && npm install && cd ../..

# 3. Configure backend environment (all external keys optional)
cp web/backend/.env.example web/backend/.env
```

*(Optional, recommended before uploading live audio/image files)* Pre-cache the frozen `AST` and `BioCLIP` backbones locally so the first upload responds quickly:
```powershell
.\web\backend\.venv\Scripts\python.exe ml_model\download_backbones.py
```

#### Environment Variables (`web/backend/.env`)
| Variable | Purpose | Required? | Default / Fallback Behavior |
| :--- | :--- | :---: | :--- |
| `DATABASE_URL` | Neon PostgreSQL SSL URI | Optional | Falls back cleanly to `web/backend/local_dev.db` (SQLite) |
| `ADAPTION_API_KEY` | Adaption Labs ecological report & JSONL key | Optional | Returns structured deterministic fallback report + copyable prompt |
| `ADAPTION_BASE_URL` | Adaption inference base URL | Optional | Defaults to `https://api.prod.adaptionlabs.ai/api/v1` |
| `ADAPTION_MODEL` | LLM model identifier | Optional | Defaults to `qwen3.5-397b` |
| `ADAPTION_CHAT_URL` | UI quick-open Adaption Chat link | Optional | Defaults to `https://adaptationlabs.ai/app/chat` |
| `FRONTEND_ORIGIN` | Allowed CORS origin | Optional | Defaults to `http://localhost:5173` |

---

### Step 2 — Run 100% Offline Evaluation & Full Integrity Suite (`< 10s`)

Reproduce all standardized deliverables in `submission_outputs/` (`blind_occupancy_predictions.csv`, `all_occupancy_predictions.csv`, `blind_trend_classifications.csv`, `optimal_field_plan_blind_30units.csv`, `EVALUATION_PROOF.json`, `SUBMISSION_REPORT.md`):
```powershell
.\web\backend\.venv\Scripts\python.exe -u run_all_offline.py
```

Run AST syntax validation, secret-leak scan, `.gitignore` hygiene check, all 7 unit/API test suites, and frontend production TypeScript/Vite build (`npm run build`):
```powershell
.\web\backend\.venv\Scripts\python.exe -u verify_submission_integrity.py
```

*(On macOS/Linux, replace `.\web\backend\.venv\Scripts\python.exe` with `./web/backend/.venv/bin/python`.)*

---

### Step 3 — Launch the Full-Stack Platform (Backend + Frontend)

Open **two terminals** from the repository root:

**Terminal 1 — FastAPI Backend (must run from `web/backend/`):**
```powershell
cd web\backend
.\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000
```
*(macOS/Linux: `cd web/backend && ./.venv/bin/python -m uvicorn main:app --host 0.0.0.0 --port 8000`)*

**Terminal 2 — React + Vite Frontend:**
```powershell
cd web\frontend
npm run dev
```

Once both servers are running:
- **Interactive Web Platform:** http://localhost:5173
- **Backend Health Check (`v3-scientific-taxonomy`):** http://localhost:8000/api/health
- **Interactive OpenAPI / Swagger Docs:** http://localhost:8000/docs

---

### Step 4 — Quick Judge Walkthrough Checklist

1. **Mission 02 — Analyze / Field Upload:**
   - Drag and drop an image/audio file (e.g., wildlife camera-trap photo, empty canopy background, or `ml_model/demo_samples/`).
   - Leave GPS/Season blank to test missing-context resilience, or enter `India`, `11.41`, `76.69`, `monsoon`, `morning` to inspect **7-level Scientific Taxonomy**, **GBIF Ecological Plausibility**, **Patch-Occlusion Saliency / CLAHE / Mel-Spectrograms**, and **Adaption Labs** reasoning.
   - Click **`Correct`**, **`Fix Label`**, or **`Not Possible → Send to Research`** to route observations into HITL stores.
2. **Unknown Biological Clusters & Live Continual Learning:**
   - Open **`Unknown Clusters`** → click **`Recompute Clusters`** (`HDBSCAN` + `UMAP`/`PCA`) → click **`Register as New Species`** on a biological cluster to expand `BeyondTheCanopyNet` (`C → C+1`) live with zero full retraining.
3. **Model & Data Hygiene Audit:**
   - Open **`Model & Data Audit`** to verify real validation metrics (`Val Macro-F1: 0.8914`, `Audio Val F1: 0.0`, `Noise Rejection: 0.9983`) without inflated claims.
4. **Bonus Mission — Ghost Population Lab (`100% OFFLINE READY`):**
   - Open **`Ghost Population Lab`**:
     - **A. Overview & Hygiene:** Inspect strict 5-fold `GroupKFold` metrics and expand the Forensic Hygiene card (`0` orphans, `443` zero-minute sensor outages preserved as `LLR = 0.0`).
     - **B. Sampling Bias vs. Ecology:** Toggle `BLIND (60)` vs `CAL (60, Ground Truth)` to compare `CENTRAL` (genuine decline), `NORTH` (outage Ghost Population), and `SOUTH` (Firmware `F2` Phantom Boom).
     - **C. Trajectory Explorer:** Filter the 600 `BLIND` pairs by `GHOST_POPULATION`, `PHANTOM_BOOM`, and `GENUINE_LOCAL_EXTINCTION`.
     - **D. MILP Field Planner:** Adjust **Budget (`12..50`, default `30`)**, **Min Sites/Region**, and **VoI Weights** to re-solve HiGHS MILP live, or click **`Log Field Audit`** to test the **Closed-Loop Bayesian Field-Audit Bridge**.
     - **E. Judge Export Pack & Recompute:** Download clean zero-leakage CSV/JSON exports or click **`Re-run Offline Pipeline`** to recompute Parts 1–4 live.

### Troubleshooting
- **Starting `uvicorn` from root fails with `No module named 'db'`:** Always `cd web/backend` first before running `uvicorn main:app`.
- **Windows PowerShell `Activate.ps1` execution policy error:** Invoke Python directly via `.\web\backend\.venv\Scripts\python.exe` without running `Activate.ps1`.
- **First audio/image inference takes ~10–15s on CPU:** `AST` and `BioCLIP` load on demand and immediately call `embedder.unload_all()` afterward to stay safe within 12 GB RAM.

---

## 5. Verified Benchmark Tables

### A. Mission 02 (`v3-scientific-taxonomy`, 83 Classes)
From `ml_model/model_bundle/model_config.json`:
- **Training Coverage:** `Animals-90 (image): 1,648`, `ESC-50 (audio): 438`, `Wild-Big-Cats-10 (image): 350`, `Intel-Scenes-BG (image): 300`
- **Validation Macro-F1:** `0.8914` (`image_val_macro_f1 = 0.8914`)
- **Noise Rejection Accuracy:** `0.9983` | **Unknown AUROC:** `0.8965` | **HDBSCAN Unknown Clusters:** `12`

### B. Bonus Mission — 5-Fold `GroupKFold` CAL Validation (60 Sites, Strict OOF)
| Model | ROC AUC | Brier Score | Log-Loss | 10-Bin ECE | Accuracy @0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Baseline | `0.8903` | `0.2915` | `1.1065` | `0.3443` | `0.5450` |
| Static Bayes | `0.9555` | `0.0814` | `0.2639` | `0.0091` | `0.8875` |
| **Generative Royle-Link Dynamic HMM** | **`0.9783`** | **`0.0561`** | **`0.1864`** | **`0.0126`** | **`0.9221`** |

- **CAL Local Extinction Validation:** `ROC-AUC = 0.9516`, `Recall = 0.8614`, `F1 = 0.7220`, `Regional Trend MAE = 0.0109`

### C. Exact 0-1 MILP 5-Way Strategy Ablation (`BLIND` Pool, Budget `30`, `>= 2`/Region)
| Strategy | Sites | Total Cost | Total VoI | Extinction Risk Covered | Ghost Sites Covered |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Exact HiGHS MILP (Bias-Corrected)** | **20** | **30** | **`10.5937`** | **`108.48`** | **13** |
| Greedy (`VoI / cost`) | 20 | 30 | `10.5937` | `108.48` | 13 |
| Uncertainty-Only MILP | 19 | 30 | `10.1104` | `94.57` | 14 |
| Naive Decline Chaser | 18 | 30 | `8.9798` | `107.58` | 11 |
| Random Feasible (500 trials) | 10.7 | 30.0 | `5.0007` | `54.82` | 6.4 |
