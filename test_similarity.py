
import os
import cv2

from image_comparison import (
    histogram_comparison,
    calculate_ssim,
    calculate_phash
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ORIGINAL_PATH = os.path.join(
    BASE_DIR, "sample_images", "image1.jpg"
)

AUGMENTED_DIR = os.path.join(
    BASE_DIR, "outputs", "augmented"
)


# --------------------------------------------------
# LOAD ORIGINAL IMAGE
# --------------------------------------------------

original = cv2.imread(ORIGINAL_PATH)

if original is None:
    raise FileNotFoundError("Original image not found!")

original_rgb = cv2.cvtColor(
    original, cv2.COLOR_BGR2RGB
)

original_gray = cv2.cvtColor(
    original_rgb, cv2.COLOR_RGB2GRAY
)


# --------------------------------------------------
# TEST AUGMENTED IMAGES
# --------------------------------------------------

for filename in os.listdir(AUGMENTED_DIR):

    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    image_path = os.path.join(
        AUGMENTED_DIR, filename
    )

    modified = cv2.imread(image_path)

    if modified is None:
        print("Unable to load:", filename)
        continue

    modified = cv2.resize(
        modified,
        (original.shape[1], original.shape[0])
    )

    modified_rgb = cv2.cvtColor(
        modified, cv2.COLOR_BGR2RGB
    )

    modified_gray = cv2.cvtColor(
        modified_rgb, cv2.COLOR_RGB2GRAY
    )

    # Histogram comparison
    histogram_score = histogram_comparison(
        original_rgb, modified_rgb
    )

    # SSIM comparison
    ssim_score, difference_map = calculate_ssim(
        original_gray, modified_gray
    )

    # pHash comparison
    hash1, hash2, distance, phash_score = calculate_phash(
        original_rgb, modified_rgb
    )

    # Display results
    print("\n-----------------------------------")
    print("Image:", filename)
    print("-----------------------------------")

    print("Histogram Score:", round(histogram_score, 4))
    print("SSIM Score:", round(ssim_score, 4))
    print("pHash Distance:", distance)
    print("pHash Similarity:", round(phash_score, 2), "%")


print("\nAll similarity tests completed!")
