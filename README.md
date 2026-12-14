# MULTI-DISEASE DETECTION FROM RETINAL FUNDUS IMAGES
### Towards Explainable Quantum Machine Learning for Retinal Disease Screening

**Authors:** Bhumika Aswal, Dr. J. Manikandan, Aparna Baghel, Sanjana Kumari, Arushi Sharma, Rabnoor Kaur Bhatia  
**Affiliation:** School of Computing Science and Engineering, VIT Bhopal University, Sehore, Madhya Pradesh, India

---

## Overview

Retinal fundus imaging captures multiple clinically relevant structures (optic disc, retinal vessels, macula, and surrounding tissue) in a single view, enabling multi-label screening of several abnormalities simultaneously.

This repository provides a reproducible six-label retinal screening pipeline built on the **Retinal Fundus Multi-Disease Image Dataset (RFMiD)** using an ImageNet-pretrained **EfficientNet-B0** backbone with six independent sigmoid outputs and **Grad-CAM** visual explainability, together with a FastAPI inference backend and interactive web frontend.

> **Disclaimer:** This system is intended strictly as a screening-support and research framework. Predicted probabilities and Grad-CAM heatmaps are model explanation aids—not lesion masks, clinical findings, or substitutes for an ophthalmologist's diagnosis.

---

## Target Disease Classes

| Code | Disease / Condition | Validation Positives ($N = 640$) |
| :--- | :--- | :---: |
| **DR** | Diabetic Retinopathy | 132 |
| **MH** | Media Haze | 102 |
| **ODC** | Optic Disc Cupping | 72 |
| **TSLN** | Tessellation | 65 |
| **DN** | Drusen | 46 |
| **MYA** | Myopia | 34 |

---

## Dataset & Methodology

- **Dataset:** **RFMiD** (3,200 colour retinal fundus photographs; official split of **1,920 training**, **640 validation**, and **640 test** images).
- **Preprocessing:**
  - Resize shorter edge to `256` pixels.
  - Training: `RandomResizedCrop` to `224 × 224`, random horizontal flip, and mild `ColorJitter`.
  - Validation / Test / Inference: deterministic `CenterCrop(224)` followed by ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Model & Training:**
  - Backbone: ImageNet-pretrained **EfficientNet-B0** with a 6-logit linear classification head and independent sigmoid outputs.
  - Optimizer & Loss: `AdamW` (learning rate `1e-4`), batch size `16`, `BCEWithLogitsLoss`, max `10` epochs with early-stopping patience `3`.
  - Checkpoint selection: best validation **Macro-F1** (achieved at **Epoch 6**).
  - Baseline decision threshold: `0.5`.
- **Explainability:** **Grad-CAM** on the final convolutional feature stage (`model.features[-1]`) generates both pure activation heatmaps and overlays on the input fundus image.

---

## Verified Baseline Results (RFMiD Validation Split, $N = 640$)

- **Macro-F1:** `0.5724` | **Micro-F1:** `0.6368`
- **Mean AUROC:** `0.9101` | **Micro AUROC:** `0.9249`
- **Hamming Loss:** `0.0760` | **Label-wise Accuracy:** `92.40%`

| Label | Accuracy (%) | Sensitivity (%) | Specificity (%) | Precision / PPV (%) | NPV (%) | F1 | AUROC | Youden's J |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DR** | 90.94 | 71.97 | 95.87 | 81.90 | 92.94 | 0.7661 | 0.9451 | 0.6784 |
| **MH** | 92.50 | 69.61 | 96.84 | 80.68 | 94.38 | 0.7474 | 0.9537 | 0.6645 |
| **ODC** | 90.31 | 34.72 | 97.36 | 62.50 | 92.17 | 0.4464 | 0.8828 | 0.3208 |
| **TSLN** | 92.03 | 49.23 | 96.87 | 64.00 | 94.41 | 0.5565 | 0.9219 | 0.4610 |
| **DN** | 92.03 | 15.22 | 97.98 | 36.84 | 93.72 | 0.2154 | 0.7724 | 0.1320 |
| **MYA** | 96.56 | 76.47 | 97.69 | 65.00 | 98.67 | 0.7027 | 0.9848 | 0.7416 |
| **Macro / Summary** | **92.40** | **52.87** | **97.10** | **65.15** | **94.38** | **0.5724** | **0.9101** | **0.4997** |

> DR, MH, and MYA show strong discrimination, while ODC and DN remain challenging due to class imbalance and missed positives—motivating class-weighted training, validation-based per-label threshold tuning, and multi-architecture comparisons in subsequent stages.

---

## Future Research Direction

Under the same fixed data split and evaluation protocol, future stages extend the verified EfficientNet-B0 baseline to:
1. Class-weighted EfficientNet-B0, ResNet-50, DenseNet-121, ConvNeXt-Tiny, Swin-T, and a ResNet-50 / Swin-T dual-branch architecture.
2. Per-label validation threshold calibration, paired significance testing (McNemar and DeLong), and held-out test evaluation.
3. Investigating **explainable quantum and quantum-inspired machine learning** components once classical benchmarks are complete.

---

## Project Structure

- `backend/fundus_detector/` — FastAPI inference server (`app.py`, `inference.py`, `requirements.txt`, `model/best_model.pth`)
- `frontend/` — Static web UI (`index.html`, `app.js`, `style.css`)
- `model/` — Trained EfficientNet-B0 checkpoint (`best_efficientnet_b0.pt`) and model definitions
- `gradcam_results/` — Pre-generated Grad-CAM heatmaps, probability charts, and `Results.csv`

---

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
