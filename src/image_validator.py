import numpy as np
from PIL import Image


def validate_image(image):
    """
    Check that an image looks like a usable X-ray.
    Returns a dict: {"valid": bool, "reason": str, "checks": dict}
    """
    checks = {}

    # 1) Size check: too small images are not usable
    w, h = image.size
    checks["size_ok"] = w >= 64 and h >= 64

    # 2) Convert to numpy arrays for the pixel checks
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    gray = np.asarray(image.convert("L"), dtype=np.float32)

    # 3) Color check: X-rays are almost grayscale.
    #    We measure how different the R, G, B channels are.
    channel_diff = (
        np.abs(rgb[..., 0] - rgb[..., 1]).mean()
        + np.abs(rgb[..., 1] - rgb[..., 2]).mean()
    ) / 2
    checks["grayscale_ok"] = bool(channel_diff < 20)

    # 4) Brightness check: not fully black or fully white
    mean_brightness = float(gray.mean())
    checks["brightness_ok"] = 15 < mean_brightness < 240

    # 5) Contrast check: a flat image has almost no variation
    contrast = float(gray.std())
    checks["contrast_ok"] = contrast > 10

    # Decide, and give the first failing reason
    if not checks["size_ok"]:
        return {"valid": False, "reason": "Image is too small.", "checks": checks}
    if not checks["grayscale_ok"]:
        return {
            "valid": False,
            "reason": "Image is too colorful to be an X-ray.",
            "checks": checks,
        }
    if not checks["brightness_ok"]:
        return {
            "valid": False,
            "reason": "Image is almost fully black or white.",
            "checks": checks,
        }
    if not checks["contrast_ok"]:
        return {"valid": False, "reason": "Image has too little contrast.", "checks": checks}

    return {"valid": True, "reason": "Image passed all checks.", "checks": checks}