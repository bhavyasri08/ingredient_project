import cv2
import matplotlib.pyplot as plt

# Load image
img = cv2.imread("images/test.jpg")

# Convert BGR to RGB (OpenCV loads in BGR)
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Display original color image
plt.imshow(rgb)
plt.axis("off")
plt.show()