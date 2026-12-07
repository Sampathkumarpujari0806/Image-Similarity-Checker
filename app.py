
import streamlit as st
import cv2
import numpy as np
import imagehash

from PIL import Image, UnidentifiedImageError
from skimage.metrics import structural_similarity as ssim


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Image Similarity Checker",
    page_icon="🖼️",
    layout="wide"
)

st.title("Image Similarity Checker")

st.write(
    "Upload two images and compare them using "
    "Histogram, SSIM and Perceptual Hashing."
)


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_images(image1, image2):

    image1 = image1.convert("RGB")
    image2 = image2.convert("RGB")

    image1 = np.array(image1)
    image2 = np.array(image2)

    height, width = image1.shape[:2]

    image2 = cv2.resize(
        image2,
        (width, height),
        interpolation=cv2.INTER_AREA
    )

    gray1 = cv2.cvtColor(
        image1,
        cv2.COLOR_RGB2GRAY
    )

    gray2 = cv2.cvtColor(
        image2,
        cv2.COLOR_RGB2GRAY
    )

    return image1, image2, gray1, gray2


# --------------------------------------------------
# HISTOGRAM COMPARISON
# --------------------------------------------------

def histogram_comparison(image1, image2):

    hsv1 = cv2.cvtColor(
        image1,
        cv2.COLOR_RGB2HSV
    )

    hsv2 = cv2.cvtColor(
        image2,
        cv2.COLOR_RGB2HSV
    )

    hist1 = cv2.calcHist(
        [hsv1],
        [0, 1],
        None,
        [50, 60],
        [0, 180, 0, 256]
    )

    hist2 = cv2.calcHist(
        [hsv2],
        [0, 1],
        None,
        [50, 60],
        [0, 180, 0, 256]
    )

    cv2.normalize(
        hist1,
        hist1,
        0,
        1,
        cv2.NORM_MINMAX
    )

    cv2.normalize(
        hist2,
        hist2,
        0,
        1,
        cv2.NORM_MINMAX
    )

    score = cv2.compareHist(
        hist1,
        hist2,
        cv2.HISTCMP_CORREL
    )

    return score


# --------------------------------------------------
# SSIM COMPARISON
# --------------------------------------------------

def calculate_ssim(gray1, gray2):

    score, similarity_map = ssim(
        gray1,
        gray2,
        full=True,
        data_range=255
    )

    difference_map = 1 - similarity_map

    difference_map = np.clip(
        difference_map * 255,
        0,
        255
    ).astype(np.uint8)

    return score, difference_map


# --------------------------------------------------
# PERCEPTUAL HASH COMPARISON
# --------------------------------------------------

def calculate_phash(image1, image2):

    pil_image1 = Image.fromarray(image1)
    pil_image2 = Image.fromarray(image2)

    hash1 = imagehash.phash(pil_image1)
    hash2 = imagehash.phash(pil_image2)

    distance = hash1 - hash2

    max_distance = 64

    similarity = (
        1 - distance / max_distance
    ) * 100

    return distance, similarity


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.subheader("Upload Images")

col1, col2 = st.columns(2)

with col1:

    uploaded_file1 = st.file_uploader(
        "Choose First Image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="image1"
    )

with col2:

    uploaded_file2 = st.file_uploader(
        "Choose Second Image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="image2"
    )


# --------------------------------------------------
# IMAGE COMPARISON
# --------------------------------------------------

if uploaded_file1 is not None and uploaded_file2 is not None:

    try:

        image1_pil = Image.open(uploaded_file1)
        image2_pil = Image.open(uploaded_file2)

        image1_pil.load()
        image2_pil.load()

        st.subheader("Uploaded Images")

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                image1_pil,
                caption="Image 1",
                use_container_width=True
            )

        with col2:

            st.image(
                image2_pil,
                caption="Image 2",
                use_container_width=True
            )

        if st.button(
            "Compare Images",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Comparing images..."):

                image1, image2, gray1, gray2 = preprocess_images(
                    image1_pil,
                    image2_pil
                )

                histogram_score = histogram_comparison(
                    image1,
                    image2
                )

                ssim_score, difference_map = calculate_ssim(
                    gray1,
                    gray2
                )

                phash_distance, phash_similarity = calculate_phash(
                    image1,
                    image2
                )

            st.subheader("Similarity Results")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Histogram Score",
                    f"{histogram_score:.4f}"
                )

            with col2:

                st.metric(
                    "SSIM Score",
                    f"{ssim_score:.4f}"
                )

            with col3:

                st.metric(
                    "pHash Similarity",
                    f"{phash_similarity:.2f}%"
                )

            st.metric(
                "pHash Hamming Distance",
                phash_distance
            )

            st.subheader("SSIM Difference Map")

            st.image(
                difference_map,
                caption="Brighter areas indicate greater structural differences",
                clamp=True,
                use_container_width=True
            )

            st.info(
                "Each algorithm measures a different aspect of similarity. "
                "These scores are not a universal accuracy percentage."
            )

    except (UnidentifiedImageError, OSError, ValueError) as error:

        st.error(f"Unable to process the uploaded images: {error}")

    except Exception as error:

        st.error(f"An unexpected error occurred: {error}")

else:

    st.info("Please upload both images to start comparison.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Image Similarity Checker | OpenCV | SSIM | Perceptual Hashing"
)
