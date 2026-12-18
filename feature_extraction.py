import cv2
import numpy as np
from skimage.feature import hog

def create_fruit_mask(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, mask = cv2.threshold(
        gray,
        245,
        255,
        cv2.THRESH_BINARY_INV
    )

    return mask


def extract_color_features(image, mask):

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    features = []

    for channel in range(3):

        hist = cv2.calcHist(
            [hsv],
            [channel],
            mask,
            [8],
            [0, 256]
        )

        hist = cv2.normalize(hist, hist).flatten()

        features.extend(hist)

    return np.array(features)


def extract_shape_features(mask):

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return np.zeros(6)

    contour = max(contours, key=cv2.contourArea)

    # Area and perimeter
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    # Bounding rectangle
    x, y, w, h = cv2.boundingRect(contour)

    # Convex hull
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    # Shape descriptors
    image_area = mask.shape[0] * mask.shape[1]

    area_ratio = area / image_area

    perimeter_norm = perimeter / np.sqrt(image_area)

    circularity = (
        4 * np.pi * area / (perimeter ** 2)
        if perimeter > 0 else 0
    )

    aspect_ratio = w / h if h > 0 else 0

    extent = area / (w * h) if w * h > 0 else 0

    solidity = area / hull_area if hull_area > 0 else 0

    return np.array([
        area_ratio,
        perimeter_norm,
        circularity,
        aspect_ratio,
        extent,
        solidity
    ])


def extract_hog_features(image, mask):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Remove the background
    fruit_gray = cv2.bitwise_and(
        gray,
        gray,
        mask=mask
    )

    # Resize image
    fruit_gray = cv2.resize(
        fruit_gray,
        (64, 64)
    )

    hog_features = hog(
        fruit_gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    return hog_features
