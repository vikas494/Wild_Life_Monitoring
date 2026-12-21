# Beyond the Canopy — Ooty Hacks 2026 (Mission 02)

Full-stack multimodal biodiversity discovery, open-set species recognition, and Human-in-the-Loop (HITL) active learning platform.

## Directory Structure

- `ml_model/` — Pure ML pipeline (`preprocessing.py`, `embedders.py`, `predictor.py`, `clustering.py`, `xai.py`) and the existing trained `model_bundle/`.
- `web/backend/` — Python FastAPI server, SQLAlchemy + psycopg3 Neon PostgreSQL integration, GBIF ecological plausibility helper, and Adaption Labs integration.
- `web/frontend/` — React + Vite + TypeScript + Tailwind CSS dashboard.

---

## 1. Environment Setup

### Backend (`web/backend/.env`)

Copy the example file and fill in your credentials:

```powershell
copy web\backend\.env.example web\backend\.env
```

Edit `web/backend/.env`:

```env
# Neon PostgreSQL (SSL required)
DATABASE_URL=postgresql+psycopg://USER:PASSWORD@HOST/DBNAME?sslmode=require

# Adaption Labs
ADAPTION_API_KEY=your_adaption_api_key
ADAPTION_BASE_URL=https://adaptionlabs.ai/app
ADAPTION_MODEL=qwen3.5-397b
ADAPTION_CHAT_URL=https://adaptationlabs.ai/app/chat

# CORS
FRONTEND_ORIGIN=http://localhost:5173
```

> **Note:** If `DATABASE_URL` is left blank, the backend falls back to a local SQLite file (`web/backend/local_dev.db`) for offline development. If `ADAPTION_API_KEY` is unset, it generates a clearly labelled deterministic fallback report and provides a **Copy Prompt & Open Adaption Chat** button.

### Install Dependencies

```powershell
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r ml_model\requirements.txt -r web\backend\requirements.txt

cd web\frontend
npm install
```

---

## 2. Running the Application

### Start the Backend (Port 8000)

```powershell
cd web\backend
.\.venv\Scripts\Activate.ps1
uvicorn main:app --host 0.0.0.0 --port 8000
```

### Start the Frontend (Port 5173)

```powershell
cd web\frontend
npm run dev
```

Open **http://localhost:5173** in your browser.

---

## 3. Judge Demo Walkthrough

1. **Analyze / Field Upload**:
   - Upload an audio clip (`.wav`/`.ogg`/`.mp3`) and/or a camera-trap image (`.jpg`/`.png`). Leave GPS/season/time blank or fill them in to demonstrate missing-modality resilience.
   - Inspect the assigned category (`KNOWN_SPECIES`, `UNKNOWN_SPECIES`, `AMBIGUOUS_CONFLICT`, or `UNFAMILIAR_OBSERVATION`) and independent `ENVIRONMENTAL_NOISE` flag (`bio_signal_prob < 0.45`).
   - Toggle **Raw vs. Denoised Spectrogram** and **Original / CLAHE / Patch-Occlusion Saliency**.
   - Review the **Explainability Panel** (modality gate weights, Mahalanobis distance vs. threshold, Energy score, GBIF plausibility, and Adaption Labs 3-part report).
2. **HITL Review Routing**:
   - Click **Correct** or **Fix Label** to route verified examples to the **DATA Store** (exportable as `adaption_hitl_dataset.jsonl`).
   - Click **Not Possible → Send to Research** to route novel or ambiguous signals to the **RESEARCH Store**.
3. **Unknown Biological Clusters**:
   - Open **Unknown Clusters** and click **Recompute Clusters** to run HDBSCAN + UMAP (automatic PCA fallback when `n < 10`), separating biological clusters from likely sensor artefacts.
4. **Overview & Model Audit**:
   - View live SQL trends in **Overview & Trends** and verified bundle metrics (`val_macro_f1: 1.0`, `unknown_auroc: 0.9832`, `hdbscan_unknown_clusters: 2`) plus data hygiene counts in **Model & Data Audit**.
