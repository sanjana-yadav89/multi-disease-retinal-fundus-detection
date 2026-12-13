# RetinaAI Frontend

A polished, responsive static frontend for the AI-Based Multi-Disease Detection from Retinal Fundus Images exhibition project.

## Included
- Landing page
- AI detection/upload workflow
- Image preview + basic client-side quality-check UI
- Multi-label prediction dashboard
- Grad-CAM visualization panel
- Dual-branch ConvNeXt + U-Net methodology section
- RFMiD dataset overview
- Training-label distribution using the uploaded RFMiD training labels
- Research gaps
- Class-imbalance analysis
- Results/comparison page with blank metrics (no fabricated experimental results)
- Evaluation metrics
- Local analysis history
- Research report generation
- Team section
- Responsive mobile layout

## Important
The prediction object in `app.js` is intentionally a DEMO payload. It is not a trained-model result.
Replace the `preds` object in `runAnalysis/showResults` with the response from your real Python/Flask/FastAPI/Streamlit inference backend.

The frontend uses the project terminology and dataset details from the supplied base paper. The RFMiD distribution chart is calculated from the supplied training label file.

## Run
Open `index.html` in a browser, or serve the folder with a local static server.

Example:
`python -m http.server 8000`

Then open:
`http://localhost:8000`

## Data used for chart
Training: 1,920 rows
Validation: 640 rows
Test: 640 rows
Top training-label counts are embedded in `index.html`.
