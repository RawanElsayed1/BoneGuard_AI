"""
BoneGuard AI - Model 1 (Classification)
Classifies a bone X-ray as Normal / Benign / Malignant with EfficientNet-B0.

Usage:
    from src.model import predict
    result = predict("xray.jpeg")      # path, PIL.Image, or numpy array
    # {"label": "Benign", "confidence": 0.91,
    #  "probabilities": {"Normal": 0.06, "Benign": 0.91, "Malignant": 0.03}}
"""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms as T

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "best_model.pth"

_model = None
_cfg = None
_device = "cuda" if torch.cuda.is_available() else "cpu"


def _build_model(name, num_classes):
    if name != "efficientnet_b0":
        raise ValueError(f"Unsupported model: {name}")
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    return m


def load_model(weights_path=None):
    """Load best_model.pth once. Path: argument > $BONEGUARD_WEIGHTS > <repo>/best_model.pth"""
    global _model, _cfg
    path = weights_path or os.environ.get("BONEGUARD_WEIGHTS") or DEFAULT_WEIGHTS
    ckpt = torch.load(path, map_location=_device, weights_only=False)
    model = _build_model(ckpt["model_name"], len(ckpt["class_names"]))
    model.load_state_dict(ckpt["state_dict"])
    model.to(_device).eval()
    _model, _cfg = model, ckpt
    return model


def letterbox(img, size):
    """Grayscale, resize longest side to `size` (keep aspect), pad to a centered black square."""
    img = img.convert("L")
    w, h = img.size
    scale = size / max(w, h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    img = img.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("L", (size, size), 0)
    canvas.paste(img, ((size - new_w) // 2, (size - new_h) // 2))
    return canvas


def preprocess(image):
    """Accepts a file path, PIL.Image or numpy array; returns a (1, 3, size, size) tensor."""
    if _cfg is None:
        load_model()
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    size, mean, std = _cfg["size"], _cfg["mean"], _cfg["std"]
    tf = T.Compose([
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
        T.Normalize([mean] * 3, [std] * 3),
    ])
    return tf(letterbox(image, size)).unsqueeze(0)


@torch.no_grad()
def predict(image):
    """Returns {"label", "confidence", "probabilities"}."""
    if _model is None:
        load_model()
    x = preprocess(image).to(_device)
    probs = torch.softmax(_model(x).float(), dim=1)[0].cpu().numpy()

    names = _cfg["class_names"]                    # ["Normal", "Benign", "Malignant"]
    mal_idx = names.index("Malignant")
    if probs[mal_idx] >= _cfg["mal_threshold"]:    # sensitive Malignant rule (threshold 0.10)
        idx = mal_idx
    else:
        idx = int(np.argmax(np.delete(probs, mal_idx)))
        idx = idx if idx < mal_idx else idx + 1

    return {
        "label": names[idx],
        "confidence": round(float(probs[idx]), 4),
        "probabilities": {n: round(float(p), 4) for n, p in zip(names, probs)},
    }


def get_model():
    """For the next stage (e.g. Grad-CAM): returns (model, config). Target layer: model.features[-1]"""
    if _model is None:
        load_model()
    return _model, _cfg
