import cv2
from PIL import Image
import matplotlib.pyplot as plt

# Load image
img = cv2.imread("images/test.jpg")

# Convert BGR to RGB
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Save grayscale image
cv2.imwrite("images/test_gray.png", gray)

# Display both images
plt.figure(figsize=(8,4))

plt.subplot(1,2,1)
plt.title("Original Image")
plt.imshow(rgb)
plt.axis("off")

plt.subplot(1,2,2)
plt.title("Grayscale Image")
plt.imshow(gray, cmap="gray")
plt.axis("off")

plt.show()