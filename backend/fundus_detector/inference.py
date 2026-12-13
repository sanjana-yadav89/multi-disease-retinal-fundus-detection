"""EfficientNet-B0 inference matching colab_rfmid_baseline.ipynb."""

import math

import cv2
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import base64
import io
from collections.abc import Mapping
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import efficientnet_b0

LABELS = ("DR", "MH", "ODC", "TSLN", "DN", "MYA")
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "model" / "best_model.pth"


def build_preprocessing():
    """Use the notebook's deterministic evaluation transform, without augmentation."""
    return transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR,
                          antialias=True),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def validate_threshold(threshold: float) -> float:
    threshold = float(threshold)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be a finite number between 0 and 1.")
    return threshold


class FundusPredictor:
    """Load weights once; accept a PIL image or image path for each prediction."""

    def __init__(self, checkpoint_path=DEFAULT_CHECKPOINT, threshold: float = 0.5):
        self.threshold = validate_threshold(threshold)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                "Trained checkpoint missing. Place it at model/best_model.pth "
                "and restart the backend. Actual inference requires this checkpoint."
            )

        # Load tensor weights only, on CPU first; never download substitute weights.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, Mapping):
            raise ValueError("Checkpoint must contain a model state dictionary.")
        if "labels" in checkpoint and tuple(checkpoint["labels"]) != LABELS:
            raise ValueError(f"Checkpoint label order must be {LABELS}.")
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        if not isinstance(state, Mapping):
            raise ValueError("Checkpoint weights must be a state dictionary.")

        model = efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(LABELS))
        model.load_state_dict(state, strict=True)
        self.model = model.to(self.device).eval()
        self.preprocess = build_preprocessing()
        self.cam = GradCAM(model=self.model, target_layers=[self.model.features[-1]])

    def predict(self, image: Image.Image | str | Path, threshold: float | None = None) -> dict:
        threshold = validate_threshold(self.threshold if threshold is None else threshold)
        if isinstance(image, (str, Path)):
            with Image.open(image) as opened:
                rgb = opened.convert("RGB")
        elif isinstance(image, Image.Image):
            rgb = image.convert("RGB")
        else:
            raise TypeError("Expected a PIL image or image path.")

        # Add a batch dimension: [3, 224, 224] -> [1, 3, 224, 224].
        batch = self.preprocess(rgb).unsqueeze(0).to(self.device)
        # Forward pass for probabilities (no_grad not used so GradCAM can work)
        logits = self.model(batch)
        if logits.shape != (1, len(LABELS)) or not torch.isfinite(logits).all().item():
            raise RuntimeError("Model returned invalid logits.")
        values = torch.sigmoid(logits)[0].detach().cpu().tolist()
        
        # Determine highest probability class
        target_category = int(np.argmax(values))
        
        # Generate Grad-CAM for the highest probability class
        grayscale_cam = self.cam(input_tensor=batch, targets=None)[0, :]
        
        # Prepare the original image for overlay (resize to 224x224 and normalize to 0-1)
        rgb_resized = rgb.resize((224, 224), Image.Resampling.BILINEAR)
        rgb_np = np.float32(rgb_resized) / 255.0
        
        # Create heatmap overlay
        cam_image = show_cam_on_image(rgb_np, grayscale_cam, use_rgb=True)
        
        # Create pure heatmap
        pure_heatmap = cv2.applyColorMap(np.uint8(255 * grayscale_cam), cv2.COLORMAP_JET)
        pure_heatmap = cv2.cvtColor(pure_heatmap, cv2.COLOR_BGR2RGB)
        
        # Convert overlay to Base64
        cam_pil = Image.fromarray(cam_image)
        buffered_overlay = io.BytesIO()
        cam_pil.save(buffered_overlay, format="JPEG")
        overlay_base64 = base64.b64encode(buffered_overlay.getvalue()).decode("utf-8")
        
        # Convert pure heatmap to Base64
        heat_pil = Image.fromarray(pure_heatmap)
        buffered_heat = io.BytesIO()
        heat_pil.save(buffered_heat, format="JPEG")
        heatmap_base64 = base64.b64encode(buffered_heat.getvalue()).decode("utf-8")
        
        probabilities = dict(zip(LABELS, values))
        return {
            "probabilities": probabilities,
            "detected_labels": [label for label, value in probabilities.items()
                                if value >= threshold],
            "threshold": threshold,
            "heatmap_base64": f"data:image/jpeg;base64,{heatmap_base64}",
            "overlay_base64": f"data:image/jpeg;base64,{overlay_base64}"
        }
