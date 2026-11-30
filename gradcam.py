import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
from pathlib import Path
from PIL import Image
from model import get_model, preprocess, predict


def _to_pil(image):
    if isinstance(image, (str, Path)):
        return Image.open(image)
    if isinstance(image, np.ndarray):
        return Image.fromarray(image)
    return image


def generate_gradcam(image, label=None, model=None, alpha=0.45):
    image = _to_pil(image)
    if max(image.size) > 1024:
        image.thumbnail((1024, 1024))
    net, cfg = get_model()
    if model is not None:
        net = model
    names = cfg["class_names"]
    if label is None:
        label = predict(image)["label"]
    target_class = label if isinstance(label, int) else names.index(label)

    device = next(net.parameters()).device
    x = preprocess(image).to(device)
    x.requires_grad_(True)

    store = {}

    def fwd_hook(module, inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = net.features[-1].register_forward_hook(fwd_hook)
    net.eval()
    with torch.enable_grad():
        out = net(x)
        net.zero_grad()
        out[0, target_class].backward()
    handle.remove()

    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["act"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().cpu().numpy()

    w, h = image.size
    size = cfg["size"]
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - nw) // 2, (size - nh) // 2
    cam = cam[top:top + nh, left:left + nw]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = np.array(
        Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    base = np.array(image.convert("L").convert("RGB"), dtype=np.float32)
    heat = matplotlib.colormaps["jet"](cam)[..., :3] * 255
    overlay = (1 - alpha) * base + alpha * heat
    return Image.fromarray(overlay.clip(0, 255).astype(np.uint8))
