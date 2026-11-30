from PIL import Image
from src.image_validator import validate_image

# 1) Real X-ray: put your uploaded image in sample_images/ and name it bone.jpeg
xray = Image.open("sample_images/bone.jpeg")
print("X-ray:", validate_image(xray))

# 2) Fake colorful image
colorful = Image.new("RGB", (300, 300), (255, 0, 0))
print("Colorful:", validate_image(colorful))

# 3) Fully black image
black = Image.new("RGB", (300, 300), (0, 0, 0))
print("Black:", validate_image(black))