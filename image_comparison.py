
import os
import cv2
import numpy as np
import imagehash
import matplotlib.pyplot as plt

from PIL import Image
from skimage.metrics import structural_similarity as ssim


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE1_PATH = os.path.join(BASE_DIR, "sample_images", "image1.jpg")
IMAGE2_PATH = os.path.join(BASE_DIR, "sample_images", "image2.jpg")


# --------------------------------------------------
# STEP 1: LOAD IMAGES
# --------------------------------------------------

def load_images():

    if not os.path.exists(IMAGE1_PATH):
        raise FileNotFoundError("Image 1 not found!")

    if not os.path.exists(IMAGE2_PATH):
        raise FileNotFoundError("Image 2 not found!")

    image1 = cv2.imread(IMAGE1_PATH)
    image2 = cv2.imread(IMAGE2_PATH)

    if image1 is None or image2 is None:
        raise ValueError("Unable to load images!")

    print("Images loaded successfully!")

    return image1, image2


# --------------------------------------------------
# STEP 2: IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_images(image1, image2):

    image2 = cv2.resize(
        image2,
        (image1.shape[1], image1.shape[0])
    )

    image1_rgb = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)
    image2_rgb = cv2.cvtColor(image2, cv2.COLOR_BGR2RGB)

    gray1 = cv2.cvtColor(image1_rgb, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(image2_rgb, cv2.COLOR_RGB2GRAY)

    print("\nPreprocessing completed successfully!")

    return image1_rgb, image2_rgb, gray1, gray2


# --------------------------------------------------
# STEP 3: HISTOGRAM COMPARISON
# --------------------------------------------------

def histogram_comparison(image1, image2):

    hsv1 = cv2.cvtColor(image1, cv2.COLOR_RGB2HSV)
    hsv2 = cv2.cvtColor(image2, cv2.COLOR_RGB2HSV)

    hist1 = cv2.calcHist(
        [hsv1], [0, 1], None,
        [50, 60], [0, 180, 0, 256]
    )

    hist2 = cv2.calcHist(
        [hsv2], [0, 1], None,
        [50, 60], [0, 180, 0, 256]
    )

    cv2.normalize(hist1, hist1, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(hist2, hist2, 0, 1, cv2.NORM_MINMAX)

    similarity = cv2.compareHist(
        hist1, hist2,
        cv2.HISTCMP_CORREL
    )

    return similarity


# --------------------------------------------------
# STEP 4: STRUCTURAL SIMILARITY (SSIM)
# --------------------------------------------------

def calculate_ssim(gray1, gray2):

    score, similarity_map = ssim(
        gray1,
        gray2,
        full=True,
        data_range=255
    )

    # Convert similarity map into a difference map
    difference_map = 1 - similarity_map

    difference_map = np.clip(
        difference_map * 255,
        0,
        255
    ).astype("uint8")

    return score, difference_map


# --------------------------------------------------
# STEP 5: PERCEPTUAL HASHING (PHASH)
# --------------------------------------------------

def calculate_phash(image1, image2):

    pil_image1 = Image.fromarray(image1)
    pil_image2 = Image.fromarray(image2)

    hash1 = imagehash.phash(pil_image1)
    hash2 = imagehash.phash(pil_image2)

    distance = hash1 - hash2

    max_distance = 64

    similarity = (1 - distance / max_distance) * 100

    return hash1, hash2, distance, similarity


# --------------------------------------------------
# STEP 6: IMAGE VISUALIZATION
# --------------------------------------------------

def visualize_images(image1, image2, gray1, gray2, diff):

    plt.figure(figsize=(14, 9))

    # Original Image 1
    plt.subplot(2, 3, 1)
    plt.imshow(image1)
    plt.title("Original Image 1")
    plt.axis("off")

    # Original Image 2
    plt.subplot(2, 3, 2)
    plt.imshow(image2)
    plt.title("Original Image 2")
    plt.axis("off")

    # Grayscale Image 1
    plt.subplot(2, 3, 3)
    plt.imshow(gray1, cmap="gray")
    plt.title("Grayscale Image 1")
    plt.axis("off")

    # Grayscale Image 2
    plt.subplot(2, 3, 4)
    plt.imshow(gray2, cmap="gray")
    plt.title("Grayscale Image 2")
    plt.axis("off")

    # SSIM Difference Map
    plt.subplot(2, 3, 5)
    plt.imshow(diff, cmap="hot", vmin=0, vmax=255)
    plt.title("SSIM Difference Map")
    plt.colorbar(label="Difference Intensity")
    plt.axis("off")

    plt.tight_layout()

    # Save visualization
    output_dir = os.path.join(BASE_DIR, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(
        output_dir,
        "comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nVisualization saved successfully!")
    print("Saved at:", output_path)

    plt.show()


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    # Load images
    image1, image2 = load_images()

    # Preprocess images
    image1_rgb, image2_rgb, gray1, gray2 = preprocess_images(
        image1, image2
    )

    # Histogram comparison
    histogram_score = histogram_comparison(
        image1_rgb, image2_rgb
    )

    # SSIM comparison
    ssim_score, diff = calculate_ssim(
        gray1, gray2
    )

    # pHash comparison
    hash1, hash2, distance, phash_similarity = calculate_phash(
        image1_rgb, image2_rgb
    )

    # Display results
    print("\n---------- IMAGE SIMILARITY RESULTS ----------")

    print("\nHistogram Similarity:", round(histogram_score, 4))

    print("SSIM Score:", round(ssim_score, 4))

    print("\nImage 1 Hash:", hash1)
    print("Image 2 Hash:", hash2)

    print("Hamming Distance:", distance)

    print("pHash Similarity:", round(phash_similarity, 2), "%")

    # Visualization
    visualize_images(
        image1_rgb,
        image2_rgb,
        gray1,
        gray2,
        diff
    )
