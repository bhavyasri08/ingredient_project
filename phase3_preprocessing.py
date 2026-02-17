import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
img = cv2.imread("images/test.jpg")

# Resize image
resized = cv2.resize(img, (224, 224))

# Convert to grayscale
gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

# Normalize image (0–1 range)
normalized = gray / 255.0

# Save processed image
cv2.imwrite("images/processed_image.png", gray)

# Display processed image
plt.imshow(gray, cmap="gray")
plt.title("Preprocessed Image")
plt.axis("off")
plt.show()