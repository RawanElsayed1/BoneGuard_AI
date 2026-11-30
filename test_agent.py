from PIL import Image
from agent import run_agent

def show(title, result):
    print("=" * 50)
    print(title)
    print("Status:", result["status"])
    print("Label:", result["label"], "| Confidence:", result["confidence"])
    print("Level:", result["confidence_level"], "| Human review:", result["needs_human_review"])
    print("Message:", result["message"])
    print("Grad-CAM:", "yes" if result["gradcam_image"] else "no")
    for line in result["trace"]:
        print("   -", line)

# Test 1: real X-ray (run it a few times to see different decisions)
xray = Image.open("sample_images/bone.jpeg").convert("RGB")
for i in range(3):
    show(f"X-ray run {i + 1}", run_agent(xray))

# Test 2: colorful image must be rejected
show("Colorful image", run_agent(Image.new("RGB", (300, 300), (255, 0, 0))))