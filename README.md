# Image Similarity Checker

## Project Overview

The **Image Similarity Checker** is a computer vision project that compares two images and measures how visually similar they are using three image-processing techniques:

- Color Histogram Comparison
- Structural Similarity Index (SSIM)
- Perceptual Hashing (pHash)

The project also includes a Streamlit web application that allows users to upload any two images from their computer and view their similarity results.

## Objectives

- Compare two images using different computer vision techniques.
- Understand how image modifications affect similarity scores.
- Identify differences in color distribution and image structure.
- Build an interactive application using Streamlit.
- Experiment with image transformations such as brightness adjustment, rotation, noise, and blurring.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Image loading and processing |
| NumPy | Numerical operations |
| Pillow (PIL) | Image handling |
| scikit-image | SSIM calculation |
| ImageHash | Perceptual hashing |
| Matplotlib | Image visualization |
| Streamlit | Interactive web application |

## Similarity Techniques

### 1. Color Histogram Comparison

Compares the color distribution of two images using HSV color space.

- Uses OpenCV's histogram calculation.
- Uses histogram correlation to measure similarity.
- A score closer to 1 indicates more similar color distributions.
- A negative score indicates a negative correlation.

### 2. Structural Similarity Index (SSIM)

Measures structural similarity between two grayscale images.

- Compares luminance, contrast, and structure.
- Scores closer to 1 indicate higher structural similarity.
- Lower scores indicate greater structural differences.
- Also generates a difference map to highlight image differences.

### 3. Perceptual Hashing (pHash)

Converts an image into a compact perceptual hash.

- Compares two image hashes using Hamming distance.
- Lower Hamming distance indicates greater similarity.
- Higher distance indicates greater differences.

**Formula used:**

`pHash Similarity = (1 - Hamming Distance / 64) × 100`

Note: pHash similarity is a normalized hash-distance score, not a probability or actual percentage of visual identity.

## Project Structure

```text
Image-Similarity-Checker/
│
├── sample_images/
│   ├── image1.jpg
│   └── image2.jpg
│
├── outputs/
│   ├── comparison.png
│   └── augmented/
│       ├── gaussian_noise.jpg
│       ├── salt_pepper_noise.jpg
│       ├── brightness_adjusted.jpg
│       ├── blurred_image.jpg
│       ├── rotated_image.jpg
│       └── brighter_test.jpg
│
├── image_comparison.py
├── image_augmentation.py
├── test_similarity.py
├── brightness_test.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Sampathkumarpujari0806/Image-Similarity-Checker.git
```

```bash
cd Image-Similarity-Checker
```



### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## How to Run the Project

### Run Image Comparison

```bash
python image_comparison.py
```

### Generate Augmented Images

```bash
python image_augmentation.py
```

### Test Similarity Metrics

```bash
python test_similarity.py
```

### Run the Streamlit Application

```bash
streamlit run app.py
```

The application opens in your browser.

Upload two images from your computer to view their similarity scores and SSIM difference map.

## Image Augmentation Experiments

To evaluate the performance of the similarity techniques, several modified versions of an original image were generated.

| Transformation | Description |
|---|---|
| Gaussian Noise | Adds random noise to pixels |
| Salt and Pepper Noise | Adds random black and white pixels |
| Brightness Adjustment | Increases image brightness |
| Gaussian Blur | Applies smoothing to the image |
| Rotation | Rotates the image by 30 degrees |

## Testing and Results

Five test scenarios were evaluated using the Streamlit application.

| Test Case | Histogram | SSIM | pHash Similarity | Hamming Distance |
|---|---:|---:|---:|---:|
| Identical Images | 1.0000 | 1.0000 | 100% | 0 |
| Similar Images (Different Dog Photos) | 0.1828 | 0.5011 | 40.62% | 38 |
| Different Images (Car vs Mountain) | 0.0063 | 0.1846 | 56.25% | 28 |
| Brightness Changed Image | 0.1295 | 0.5359 | 93.75% | 4 |
| Rotated Image | -0.0320 | 0.0555 | 46.88% | 34 |

### Key Observations

- Identical images produce maximum similarity scores.
- Different images generally produce lower histogram and SSIM scores.
- Brightness changes affect histogram comparison more strongly.
- pHash is relatively robust to moderate brightness changes.
- Rotation significantly reduces SSIM and pHash similarity.
- Different images of the same object can still have low similarity scores because of changes in pose, background, lighting, and composition.

## Application Features

- Upload any two images from your computer.
- Supports JPG, JPEG, PNG, BMP, and WEBP formats.
- Displays both uploaded images.
- Calculates histogram similarity.
- Calculates SSIM score.
- Calculates pHash similarity and Hamming distance.
- Displays an SSIM difference map.
- Provides an interactive interface using Streamlit.

## Limitations

- The current implementation resizes the second image to match the first image's dimensions, which can distort image proportions.
- Histogram comparison does not consider the spatial arrangement of objects.
- SSIM is sensitive to image alignment and structural changes.
- pHash is not rotation-invariant.
- The system measures visual similarity, not semantic similarity. Two different photographs of the same object may receive low similarity scores.

## Future Improvements

- Improve image resizing while preserving aspect ratio.
- Implement image alignment before comparison.
- Explore feature-based techniques such as ORB and SIFT.
- Experiment with more advanced similarity approaches.
- Improve the user interface with additional visualizations.

## Learning Outcomes

Through this project, I gained practical experience in:

- Image loading and preprocessing using OpenCV.
- Color histogram analysis.
- Structural similarity measurement.
- Perceptual hashing.
- Image augmentation techniques.
- Building interactive computer vision applications with Streamlit.
- Evaluating image-processing algorithms through experiments.

## Author

**Sampath Kumar Pujari**

Aspiring Data Scientist

GitHub: [Sampathkumarpujari0806](https://github.com/Sampathkumarpujari0806)