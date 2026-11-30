from datetime import datetime


def generate_report(outcome):
    """Build a text report from the agent's outcome dict."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = []
    lines.append("BONEGUARD AI - X-RAY ANALYSIS REPORT")
    lines.append("=" * 40)
    lines.append(f"Date: {now}")
    lines.append(f"Status: {outcome['status'].upper()}")
    lines.append("")

    if outcome["status"] in ("rejected", "error"):
        lines.append("Result: Analysis could not be completed.")
        lines.append(f"Reason: {outcome['message']}")
    else:
        lines.append(f"Prediction: {outcome['label']}")
        lines.append(
            f"Confidence: {outcome['confidence']:.1%} ({outcome['confidence_level']})"
        )

        probs = outcome.get("probabilities")
        if probs:
            lines.append("")
            lines.append("Class probabilities:")
            for name, value in probs.items():
                lines.append(f"  - {name}: {value:.1%}")

        lines.append("")
        lines.append(
            f"Human review required: {'YES' if outcome['needs_human_review'] else 'No'}"
        )
        lines.append(
            f"Grad-CAM explanation: {'Included' if outcome['gradcam_image'] else 'Not generated'}"
        )
        lines.append("")
        lines.append(f"Summary: {outcome['message']}")

    lines.append("")
    lines.append("Agent decision trace:")
    for step in outcome["trace"]:
        lines.append(f"  * {step}")

    lines.append("")
    lines.append("DISCLAIMER: This is a decision-support tool and not a")
    lines.append("final diagnosis. A qualified radiologist must confirm all findings.")
    return "\n".join(lines)