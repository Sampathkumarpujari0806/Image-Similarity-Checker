

import os
import cv2
import numpy as np


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_PATH = os.path.join(
    BASE_DIR, "sample_images", "image1.jpg"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs", "augmented"
)


# --------------------------------------------------
# 1. GAUSSIAN NOISE
# --------------------------------------------------

def add_gaussian_noise(image):

    noise = np.random.normal(
        0, 20, image.shape
    )

    noisy_image = image.astype(np.float32) + noise

    noisy_image = np.clip(
        noisy_image, 0, 255
    ).astype(np.uint8)

    return noisy_image


# --------------------------------------------------
# 2. SALT AND PEPPER NOISE
# --------------------------------------------------

def add_salt_pepper_noise(image):

    noisy_image = image.copy()

    height, width = image.shape[:2]

    total_pixels = height * width

    noise_pixels = int(0.02 * total_pixels)

    # Salt noise (white pixels)
    salt_coordinates = (
        np.random.randint(0, height, noise_pixels),
        np.random.randint(0, width, noise_pixels)
    )

    noisy_image[
        salt_coordinates[0],
        salt_coordinates[1]
    ] = 255

    # Pepper noise (black pixels)
    pepper_coordinates = (
        np.random.randint(0, height, noise_pixels),
        np.random.randint(0, width, noise_pixels)
    )

    noisy_image[
        pepper_coordinates[0],
        pepper_coordinates[1]
    ] = 0

    return noisy_image


# --------------------------------------------------
# 3. BRIGHTNESS ADJUSTMENT
# --------------------------------------------------

def adjust_brightness(image):

    brightness_value = 40

    bright_image = cv2.convertScaleAbs(
        image,
        alpha=1.0,
        beta=brightness_value
    )

    return bright_image


# --------------------------------------------------
# 4. GAUSSIAN BLUR
# --------------------------------------------------

def apply_gaussian_blur(image):

    blurred_image = cv2.GaussianBlur(
        image,
        (7, 7),
        0
    )

    return blurred_image


# --------------------------------------------------
# 5. ROTATION
# --------------------------------------------------

def rotate_image(image):

    height, width = image.shape[:2]

    center = (width // 2, height // 2)

    rotation_matrix = cv2.getRotationMatrix2D(
        center,
        30,
        1.0
    )

    rotated_image = cv2.warpAffine(
        image,
        rotation_matrix,
        (width, height)
    )

    return rotated_image


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

def main():

    # Create output directory
    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # Load original image
    image = cv2.imread(IMAGE_PATH)

    if image is None:
        raise FileNotFoundError(
            f"Image not found: {IMAGE_PATH}"
        )

    print("Original image loaded successfully!")
    print("Image Shape:", image.shape)

    # Generate augmented images
    augmented_images = {

        "gaussian_noise.jpg":
            add_gaussian_noise(image),

        "salt_pepper_noise.jpg":
            add_salt_pepper_noise(image),

        "brightness_adjusted.jpg":
            adjust_brightness(image),

        "blurred_image.jpg":
            apply_gaussian_blur(image),

        "rotated_image.jpg":
            rotate_image(image)
    }

    # Save augmented images
    for filename, augmented_image in augmented_images.items():

        output_path = os.path.join(
            OUTPUT_DIR,
            filename
        )

        cv2.imwrite(
            output_path,
            augmented_image
        )

        print("Saved:", output_path)

    print("\nAll augmented images generated successfully!")


if __name__ == "__main__":
    main()
