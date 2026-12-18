"""
Fruit Classifier - Streamlit web app
====================================

Upload a photo of a fruit and the app predicts one of five classes:
Apple, Banana, Orange, Mango or Grape.

Pipeline (identical to the training notebook `processing.ipynb`):

    image -> mask -> [color (24) | shape (6) | HOG (1764)] = 1794 features
          -> StandardScaler.transform() -> LogisticRegression

The four feature functions are imported UNCHANGED from `feature_extraction.py`.
The scaler is only ever used with `.transform()` - never `.fit()`.

Run locally with:   streamlit run app.py
"""

import io
import json
from pathlib import Path
import sys
import os

st.write("Python version:", sys.version)
st.write("Python executable:", sys.executable)

try:
    import cv2
    st.write("OpenCV version:", cv2.__version__)
except Exception as e:
    st.error(f"OpenCV import failed: {repr(e)}")
    st.stop()

import joblib
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

# The exact functions used during training (copied from processing.ipynb).
from feature_extraction import (
    create_fruit_mask,
    extract_color_features,
    extract_shape_features,
    extract_hog_features,
)

# --------------------------------------------------------------------------
# Paths (relative to this file, so it works locally and on Streamlit Cloud)
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fruit_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
CLASS_NAMES_PATH = BASE_DIR / "config" / "class_names.json"
CONFIG_PATH = BASE_DIR / "config" / "config.json"

REQUIRED_FILES = [MODEL_PATH, SCALER_PATH, CLASS_NAMES_PATH, CONFIG_PATH]

# --------------------------------------------------------------------------
# Feature layout (must match training: color -> shape -> HOG)
# --------------------------------------------------------------------------
N_COLOR = 24
N_SHAPE = 6
N_HOG = 1764
N_TOTAL = N_COLOR + N_SHAPE + N_HOG  # 1794
EXPECTED_FEATURE_ORDER = ["color", "shape", "hog"]

# --------------------------------------------------------------------------
# App settings
# --------------------------------------------------------------------------
MAX_UPLOAD_MB = 10
MAX_PIXELS = 40_000_000       # refuse absurdly large images (memory safety)
LOW_CONFIDENCE = 0.60         # show a hint below this top probability

# The training images (Fruits-360, 100x100, white background) were square.
# When True, an uploaded photo is padded with white to a square and resized to
# config["image_size"] BEFORE feature extraction, so it looks like the training
# images. Set to False to feed the uploaded image to the pipeline untouched.
MATCH_TRAINING_CANVAS = True

FRUIT_EMOJI = {
    "Apple": "🍎",
    "Banana": "🍌",
    "Orange": "🍊",
    "Mango": "🥭",
    "Grape": "🍇",
}


# ==========================================================================
# Loading (cached: runs once per server process, not on every click)
# ==========================================================================
@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    """Load model, scaler and JSON configs, and check they are consistent."""
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_names_json = json.load(f)

    # --- the scaler must be already fitted (we never fit it here) ---------
    if not hasattr(scaler, "mean_") or not hasattr(scaler, "scale_"):
        raise ValueError("scaler.pkl is not a fitted StandardScaler.")
    if not hasattr(model, "predict") or not hasattr(model, "classes_"):
        raise ValueError("fruit_model.pkl is not a fitted scikit-learn classifier.")

    # --- dimensions: config == code == scaler == model --------------------
    if config.get("total_features") != N_TOTAL:
        raise ValueError(
            f"config.json says total_features={config.get('total_features')}, "
            f"but the pipeline produces {N_TOTAL}."
        )
    if scaler.n_features_in_ != N_TOTAL:
        raise ValueError(
            f"The scaler expects {scaler.n_features_in_} features, "
            f"but the pipeline produces {N_TOTAL}."
        )
    if model.n_features_in_ != N_TOTAL:
        raise ValueError(
            f"The model expects {model.n_features_in_} features, "
            f"but the pipeline produces {N_TOTAL}."
        )
    if config.get("feature_order") != EXPECTED_FEATURE_ORDER:
        raise ValueError(
            f"config.json feature_order is {config.get('feature_order')}, "
            f"expected {EXPECTED_FEATURE_ORDER}."
        )

    # --- class names -------------------------------------------------------
    # IMPORTANT: the model was trained with text labels, so scikit-learn sorted
    # them alphabetically: ['Apple','Banana','Grape','Mango','Orange'].
    # That is NOT the order in class_names.json, so we trust model.classes_
    # for the probability columns and only use the JSON as a cross-check.
    classes = [str(c) for c in model.classes_]
    if set(classes) != set(class_names_json):
        raise ValueError(
            f"Class names in the model {classes} do not match "
            f"class_names.json {class_names_json}."
        )

    return {
        "model": model,
        "scaler": scaler,
        "config": config,
        "classes": classes,
    }


# ==========================================================================
# Image handling
# ==========================================================================
def decode_image(file_bytes: bytes):
    """Decode uploaded bytes into (PIL RGB image, OpenCV BGR array).

    Handles EXIF rotation (phone photos) and transparent PNGs (transparent
    areas become white, because the segmentation expects a white background).
    Raises ValueError for anything that is not a readable image.
    """
    try:
        pil = Image.open(io.BytesIO(file_bytes))
        pil.load()  # force full decoding so corrupt files fail here
    except Exception as exc:
        raise ValueError("The file could not be read as an image.") from exc

    if pil.width * pil.height > MAX_PIXELS:
        raise ValueError("The image is too large. Please upload a smaller one.")

    pil = ImageOps.exif_transpose(pil)

    # Flatten transparency onto a white background.
    if pil.mode in ("RGBA", "LA") or (pil.mode == "P" and "transparency" in pil.info):
        rgba = pil.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        pil = Image.alpha_composite(background, rgba)

    pil_rgb = pil.convert("RGB")

    # OpenCV (and the training code) use BGR channel order.
    bgr = cv2.cvtColor(np.array(pil_rgb), cv2.COLOR_RGB2BGR)
    return pil_rgb, bgr


def prepare_for_pipeline(bgr: np.ndarray, image_size) -> np.ndarray:
    """Make the uploaded image look like a training image (square, 100x100).

    Non-square photos are padded with white (never stretched), so shapes such
    as a banana keep their real aspect ratio.
    """
    if not MATCH_TRAINING_CANVAS:
        return bgr

    target_w, target_h = int(image_size[0]), int(image_size[1])
    h, w = bgr.shape[:2]
    side = max(h, w)

    if h != w:
        top = (side - h) // 2
        bottom = side - h - top
        left = (side - w) // 2
        right = side - w - left
        bgr = cv2.copyMakeBorder(
            bgr, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=(255, 255, 255),
        )

    return cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)


# ==========================================================================
# Feature extraction (same order and same functions as in training)
# ==========================================================================
def extract_features(image_bgr: np.ndarray):
    """Return (feature_vector with 1794 values, mask)."""
    mask = create_fruit_mask(image_bgr)

    color = extract_color_features(image_bgr, mask)   # 24
    shape = extract_shape_features(mask)              # 6
    hog_f = extract_hog_features(image_bgr, mask)     # 1764

    # Safety checks - if any block has the wrong size, stop with a clear error.
    for name, block, expected in (
        ("color", color, N_COLOR),
        ("shape", shape, N_SHAPE),
        ("hog", hog_f, N_HOG),
    ):
        if block.shape != (expected,):
            raise ValueError(
                f"{name} features have shape {block.shape}, expected ({expected},)."
            )

    # Training stored the features as float32 before scaling; do the same.
    features = np.concatenate([color, shape, hog_f]).astype(np.float32)

    if features.shape != (N_TOTAL,):
        raise ValueError(f"Feature vector has shape {features.shape}, expected ({N_TOTAL},).")
    if not np.all(np.isfinite(features)):
        raise ValueError("The extracted features contain NaN or infinite values.")

    return features, mask


def classify(features: np.ndarray, artifacts: dict):
    """Scale the features (transform only!) and predict.

    Returns (predicted_label, {class_name: probability} or None).
    """
    model = artifacts["model"]
    scaler = artifacts["scaler"]

    x = features.reshape(1, -1)
    x_scaled = scaler.transform(x)          # NEVER fit / fit_transform here
    predicted = str(model.predict(x_scaled)[0])

    probabilities = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x_scaled)[0]
        # proba columns follow model.classes_ (this is the training label order)
        probabilities = {str(c): float(p) for c, p in zip(model.classes_, proba)}

    return predicted, probabilities


# ==========================================================================
# Streamlit UI
# ==========================================================================
def show_missing_files(missing):
    st.error("Some required project files are missing, so the app cannot start.")
    st.markdown("**Missing files:**")
    for path in missing:
        st.code(str(path.relative_to(BASE_DIR)))
    st.info(
        "Expected layout:\n\n"
        "```\n"
        "app.py\nfeature_extraction.py\n"
        "models/fruit_model.pkl\nmodels/scaler.pkl\n"
        "config/class_names.json\nconfig/config.json\n"
        "```"
    )


def main():
    st.set_page_config(page_title="Fruit Classifier", page_icon="🍎", layout="centered")

    st.title("🍎 Fruit Classifier")
    st.write(
        "Upload a picture of a single fruit and the model will tell you whether "
        "it is an **Apple, Banana, Orange, Mango or Grape**."
    )

    with st.sidebar:
        st.header("Tips")
        st.markdown(
            "- Use **one fruit** in the picture.\n"
            "- Use a **plain white background** - the model was trained on "
            "white-background images.\n"
            "- Make sure the whole fruit is visible.\n"
            f"- Maximum file size: {MAX_UPLOAD_MB} MB."
        )

    # ---- 1. make sure all files exist -----------------------------------
    missing = [p for p in REQUIRED_FILES if not p.is_file()]
    if missing:
        show_missing_files(missing)
        st.stop()

    # ---- 2. load model / scaler once ------------------------------------
    try:
        artifacts = load_artifacts()
    except Exception as exc:  # corrupted pickle, version mismatch, wrong sizes ...
        st.error(f"Could not load the model files: {exc}")
        st.info(
            "If this mentions a scikit-learn version, install the version the "
            "model was trained with (see requirements.txt)."
        )
        st.stop()

    # ---- 3. upload -------------------------------------------------------
    uploaded = st.file_uploader(
        "Choose an image (JPG, JPEG or PNG)", type=["jpg", "jpeg", "png"]
    )

    if uploaded is None:
        st.info("Please upload an image to get started.")
        return

    file_bytes = uploaded.getvalue()

    if len(file_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"The file is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller image.")
        return

    try:
        pil_rgb, bgr = decode_image(file_bytes)
    except ValueError as exc:
        st.error(str(exc))
        return

    st.image(pil_rgb, caption="Uploaded image", use_container_width=True)

    # ---- 4. classify -----------------------------------------------------
    if not st.button("Classify Fruit", type="primary"):
        return

    try:
        with st.spinner("Analysing image..."):
            prepared = prepare_for_pipeline(bgr, artifacts["config"]["image_size"])
            features, mask = extract_features(prepared)

            foreground = np.count_nonzero(mask) / mask.size
            if foreground == 0:
                st.error(
                    "No fruit was found. The segmentation treats near-white pixels "
                    "as background, so a white or very bright object cannot be detected."
                )
                return

            predicted, probabilities = classify(features, artifacts)
    except Exception as exc:
        st.error(f"Something went wrong while processing the image: {exc}")
        return

    # ---- 5. show the result ---------------------------------------------
    emoji = FRUIT_EMOJI.get(predicted, "")
    st.success(f"Prediction: **{predicted}** {emoji}")

    if foreground > 0.98:
        st.warning(
            "Almost the whole image was detected as 'fruit', which usually means "
            "the background is not white. The prediction may be unreliable."
        )

    if probabilities is not None:
        st.subheader("Prediction probabilities")
        for name, p in sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True):
            st.progress(min(max(p, 0.0), 1.0), text=f"{name}: {p * 100:.1f}%")

        if max(probabilities.values()) < LOW_CONFIDENCE:
            st.warning(
                "The model is not very confident. Try a clearer photo of a single "
                "fruit on a white background."
            )
    else:
        st.caption("This model does not provide prediction probabilities.")

    with st.expander("Show processing details"):
        st.write(
            f"Feature vector: **{features.shape[0]}** values "
            f"({N_COLOR} color + {N_SHAPE} shape + {N_HOG} HOG)."
        )
        col1, col2 = st.columns(2)
        col1.image(cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB),
                   caption="Image fed to the pipeline", use_container_width=True)
        col2.image(mask, caption="Fruit mask (white = fruit)", use_container_width=True)


if __name__ == "__main__":
    main()
