import pytesseract
import cv2
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

#connect
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# ================= OCR FUNCTION =================
def detect_from_packet(image_path):

   
    pil_img = Image.open(image_path).convert("RGB")

  
    img = np.array(pil_img)

   
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

 
    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

   
    plt.imshow(thresh, cmap="gray")
    plt.title("Processed Image (OCR Input)")
    plt.axis("off")
    plt.show()

    
    text = pytesseract.image_to_string(thresh)

   
    ingredients = text.replace("\n", " ").split(",")

    cleaned = [i.strip() for i in ingredients if i.strip()]

    return cleaned


# ================= CNN MOCK FUNCTION =================
# (Later you can replace with real CNN)
def detect_raw_ingredient(image_path):
    return ["Tomato"]


# ================= MAIN =================


image_path = r"C:\ingredient_project\images\packet.jpg"

# Decision logic (Phase 6)
if "packet" in image_path.lower():
    result = detect_from_packet(image_path)
else:
    result = detect_raw_ingredient(image_path)

# Output (Phase 7)
print("\n==============================")
print("   SMART INGREDIENT DETECTOR")
print("==============================\n")

if len(result) == 0:
    print("No ingredients detected.")
else:
    for i, item in enumerate(result, 1):
        print(f"{i}. {item}")