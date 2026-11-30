import random
from PIL import Image, ImageDraw


def predict(image):
    """Mock of Person 1's predict(). Returns a fake but realistically shaped result."""
    labels = ["Normal", "Benign", "Malignant"]
    probs = [random.random() for _ in labels]
    total = sum(probs)
    probs = [p / total for p in probs]

    best = probs.index(max(probs))
    return {
        "label": labels[best],
        "confidence": round(probs[best], 4),
        "probabilities": {
            labels[i]: round(probs[i], 4) for i in range(3)
        },
    }


def generate_gradcam(image, label=None):
    """Mock of Person 2's generate_gradcam(). Draws a red blob in the center."""
    result = image.copy().convert("RGB")
    overlay = Image.new("RGB", result.size, (0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    w, h = result.size
    draw.ellipse(
        [w * 0.30, h * 0.30, w * 0.70, h * 0.70],
        fill=(255, 0, 0),
    )
    return Image.blend(result, overlay, alpha=0.35)