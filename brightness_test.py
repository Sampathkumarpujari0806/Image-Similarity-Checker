
import cv2
import os

# Load original image
image = cv2.imread("sample_images/image1.jpg")

if image is None:
    raise FileNotFoundError("Original image not found!")

# Increase brightness
brighter = cv2.convertScaleAbs(
    image,
    alpha=1.0,
    beta=40
)

# Save brighter image
output_path = "outputs/augmented/brighter_test.jpg"

os.makedirs("outputs/augmented", exist_ok=True)

saved = cv2.imwrite(output_path, brighter)

print("Image saved:", saved)
print("Saved location:", os.path.abspath(output_path))

# Display original and brighter images
cv2.imshow("Original Image", image)
cv2.imshow("Brighter Image", brighter)

cv2.waitKey(0)
cv2.destroyAllWindows()
