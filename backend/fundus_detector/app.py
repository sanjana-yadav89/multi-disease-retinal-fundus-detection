"""Multipart image API for the six-label retinal fundus model."""

import io
import logging
import os
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

if __package__:
    from .inference import FundusPredictor, LABELS, validate_threshold
else:
    from inference import FundusPredictor, LABELS, validate_threshold

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
EXTENSIONS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
MIME_TYPES = {"JPEG": "image/jpeg", "PNG": "image/png"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = None
    app.state.model_error = None
    app.state.inference_lock = Lock()
    try:
        threshold = validate_threshold(os.getenv("PREDICTION_THRESHOLD", "0.5"))
        app.state.predictor = FundusPredictor(threshold=threshold)
    except FileNotFoundError as exc:
        app.state.model_error = str(exc)
        logger.warning("%s", exc)
    except Exception:
        logger.exception("Model initialization failed")
        app.state.model_error = (
            "Model initialization failed. Check the checkpoint, label order, "
            "PREDICTION_THRESHOLD, and backend logs; then restart."
        )
    yield
    app.state.predictor = None


from fastapi.middleware.cors import CORSMiddleware
app = FastAPI(title="Fundus Disease Detection API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionResponse(BaseModel):
    probabilities: dict[str, float]
    detected_labels: list[str]
    threshold: float
    heatmap_base64: str | None = None
    overlay_base64: str | None = None


@app.get("/")
def status():
    return {"status": "running", "service": "Fundus Disease Detection API", "docs": "/docs"}


@app.get("/health")
def health(request: Request):
    predictor = request.app.state.predictor
    return JSONResponse(status_code=200 if predictor is not None else 503, content={
        "backend": "healthy",
        "model": "ready" if predictor is not None else "unavailable",
        "device": str(predictor.device) if predictor is not None else None,
        "labels": list(LABELS),
        "default_threshold": predictor.threshold if predictor is not None else None,
        "detail": request.app.state.model_error,
    })


def decode_upload(file: UploadFile) -> Image.Image:
    """Check declared type, byte limit, actual format, and full image integrity."""
    expected = EXTENSIONS.get(Path(file.filename or "").suffix.lower())
    if expected is None or file.content_type != MIME_TYPES[expected]:
        raise HTTPException(415, "Upload a JPG/JPEG/PNG file with its matching image MIME type.")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(400, "Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image must be at most 10 MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format != expected:
                    raise HTTPException(415, "Image content does not match its declared file type.")
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(413, "Image must contain at most 25 million pixels.")
                if getattr(image, "n_frames", 1) != 1:
                    raise HTTPException(400, "Upload a single-frame image.")
                image.verify()
            # Reopen after verify, then force decoding to reject truncated images.
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                return image.convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(413, "Image dimensions are too large.") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(400, "File is not a valid, complete JPEG or PNG image.") from exc


@app.post("/predict", response_model=PredictionResponse)
def predict(
    request: Request,
    file: UploadFile = File(..., description="JPG/JPEG/PNG fundus image, at most 10 MiB"),
    threshold: float | None = Query(None, ge=0, le=1, description="Overrides the default 0.5"),
):
    # A synchronous route runs decoding and PyTorch work in FastAPI's thread pool.
    try:
        image = decode_upload(file)
    finally:
        file.file.close()
    try:
        predictor = request.app.state.predictor
        if predictor is None:
            raise HTTPException(503, request.app.state.model_error)
        try:
            # Serialize inference to avoid concurrent GPU memory spikes in this demo.
            with request.app.state.inference_lock:
                return predictor.predict(image, threshold=threshold)
        except Exception as exc:
            logger.exception("Inference failed")
            raise HTTPException(500, "Inference failed. Check the backend logs.") from exc
    finally:
        image.close()
