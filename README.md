# MULTI-DISEASE DETECTION FROM RETINAL FUNDUS IMAGES
### Towards Explainable Quantum Machine Learning for Retinal Disease Screening

AI-based multi-label retinal fundus disease detection system using EfficientNet-B0 with live Grad-CAM explainability.

Supported classes: **DR** (Diabetic Retinopathy), **MH** (Macular Hole), **ODC** (Optic Disc Cupping), **TSLN** (Tessellation), **DN** (Drusen), and **MYA** (Myopia).

## Project Structure

- `backend/fundus_detector/` — FastAPI inference server (`app.py`, `inference.py`, `requirements.txt`, `model/best_model.pth`)
- `frontend/` — Static web UI (`index.html`, `app.js`, `style.css`)
- `model/` — Trained EfficientNet-B0 checkpoint (`best_efficientnet_b0.pt`) and model definitions
- `gradcam_results/` — Pre-generated Grad-CAM heatmaps, probability charts, and `Results.csv`

## How to Run

### 1. Start the Backend

```powershell
cd backend\fundus_detector
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

The API will run at `http://localhost:8000` (Swagger docs at `http://localhost:8000/docs`).

### 2. Open the Frontend

Open `frontend/index.html` directly in your browser, or serve the `frontend` folder with a static server (use a different port than 8000, since the backend uses port 8000):

```powershell
cd frontend
python -m http.server 5500
```

Then open `http://localhost:5500` in your browser, upload a retinal fundus image, and run analysis.
