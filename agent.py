from src.image_validator import validate_image

# ---------------------------------------------------------------
# Real functions if teammates delivered them, otherwise mocks.
# ---------------------------------------------------------------
try:
    from model import predict
    USING_REAL_MODEL = True
except ImportError:
    from src.mocks import predict
    USING_REAL_MODEL = False

try:
    from gradcam import generate_gradcam
    USING_REAL_GRADCAM = True
except ImportError:
    from src.mocks import generate_gradcam
    USING_REAL_GRADCAM = False

# ---------------------------------------------------------------
# Decision thresholds (easy to change in one place)
# ---------------------------------------------------------------
LOW_CONFIDENCE = 0.60    # below this -> human review
HIGH_CONFIDENCE = 0.80   # at/above this -> "High" confidence
VALID_LABELS = {"Normal", "Benign", "Malignant"}


def _check_prediction(result):
    """Make sure predict() returned the agreed format."""
    if not isinstance(result, dict):
        return "predict() did not return a dict."
    if "label" not in result or "confidence" not in result:
        return "predict() result must contain 'label' and 'confidence'."
    if result["label"] not in VALID_LABELS:
        return f"Unknown label: {result['label']}"
    if not 0.0 <= float(result["confidence"]) <= 1.0:
        return "Confidence must be between 0 and 1."
    return None


def _call_gradcam(image, label):
    """Call Grad-CAM supporting both signatures: (image) and (image, label)."""
    try:
        return generate_gradcam(image, label)
    except TypeError:
        return generate_gradcam(image)


def run_agent(image):
    """
    The BoneGuard agent workflow.
    Returns a dict with: status, label, confidence, confidence_level,
    probabilities, gradcam_image, needs_human_review, message, trace.
    """
    trace = []  # a log of every step and decision

    outcome = {
        "status": "ok",
        "label": None,
        "confidence": None,
        "confidence_level": None,
        "probabilities": None,
        "gradcam_image": None,
        "needs_human_review": False,
        "message": "",
        "trace": trace,
    }

    # ---------------- Step 1: validate the image ----------------
    trace.append("Step 1: Validating the image...")
    check = validate_image(image)
    if not check["valid"]:
        trace.append(f"Decision: REJECT. Reason: {check['reason']}")
        outcome["status"] = "rejected"
        outcome["message"] = check["reason"]
        return outcome
    trace.append("Decision: image is valid, continue.")

    # ---------------- Step 2: classification tool ----------------
    source = "real model" if USING_REAL_MODEL else "mock model"
    trace.append(f"Step 2: Calling predict() ({source})...")
    try:
        result = predict(image)
    except Exception as error:
        trace.append(f"Decision: STOP. predict() crashed: {error}")
        outcome["status"] = "error"
        outcome["message"] = f"Classification failed: {error}"
        return outcome

    problem = _check_prediction(result)
    if problem:
        trace.append(f"Decision: STOP. Bad predict() output: {problem}")
        outcome["status"] = "error"
        outcome["message"] = problem
        return outcome

    label = result["label"]
    confidence = float(result["confidence"])
    outcome["label"] = label
    outcome["confidence"] = confidence
    outcome["probabilities"] = result.get("probabilities")
    trace.append(f"Result: {label} with confidence {confidence:.1%}.")

    # ---------------- Step 3: review the confidence ----------------
    trace.append("Step 3: Reviewing the confidence...")
    if confidence < LOW_CONFIDENCE:
        outcome["confidence_level"] = "Low"
        outcome["needs_human_review"] = True
        outcome["status"] = "needs_review"
        outcome["message"] = (
            "Confidence is low. A radiologist must review this image."
        )
        trace.append("Decision: LOW confidence -> request HUMAN REVIEW, skip Grad-CAM.")
        return outcome

    if confidence >= HIGH_CONFIDENCE:
        outcome["confidence_level"] = "High"
        trace.append("Decision: HIGH confidence.")
    else:
        outcome["confidence_level"] = "Moderate"
        outcome["needs_human_review"] = True
        trace.append("Decision: MODERATE confidence, add a caution note.")

    # ---------------- Step 4: Grad-CAM when needed ----------------
    if label == "Normal" and confidence >= HIGH_CONFIDENCE:
        trace.append("Step 4: Normal with high confidence -> Grad-CAM not needed.")
    else:
        source = "real" if USING_REAL_GRADCAM else "mock"
        trace.append(f"Step 4: Calling generate_gradcam() ({source})...")
        try:
            outcome["gradcam_image"] = _call_gradcam(image, label)
            trace.append("Grad-CAM generated successfully.")
        except Exception as error:
            trace.append(f"Grad-CAM FAILED: {error}. Continuing without it.")

    # ---------------- Step 5: final message ----------------
    if label == "Malignant":
        outcome["message"] = (
            "Findings are suspicious for a malignant lesion. "
            "Urgent specialist review is recommended."
        )
    elif label == "Benign":
        outcome["message"] = (
            "Findings suggest a benign lesion. Follow-up by a specialist is advised."
        )
    else:
        outcome["message"] = "No suspicious findings detected."

    if outcome["confidence_level"] == "Moderate":
        outcome["message"] += " Confidence is moderate, so a doctor should confirm."

    trace.append("Step 5: Final result prepared.")
    return outcome