from PIL import Image
from agent import run_agent
from src.report_generator import generate_report

xray = Image.open("sample_images/bone.jpeg").convert("RGB")
print(generate_report(run_agent(xray)))