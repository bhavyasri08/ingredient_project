import pytesseract
import cv2
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt


pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


image_path = r"C:\ingredient_project\images\packet.jpg"

# Load image using PIL
pil_img = Image.open(image_path).convert("RGB")

# to OpenCV format
img = np.array(pil_img)

#  to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


thresh = cv2.adaptiveThreshold(
    gray,    #color
    255,      #pixel
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    11,                #size
    2              #brightness adjustment 
)


plt.imshow(thresh, cmap="gray")
plt.title("Image  To OCR")
plt.axis("off")
plt.show()

#words to text 
text = pytesseract.image_to_string(thresh)

print("\n========= Extracted Text =========\n")
print(text)

# Clean ingredients
ingredients = text.replace("\n", " ").split(",")

print("\n========= Ingredients List =========\n")
for i in ingredients:
    if i.strip():
        print("-", i.strip())