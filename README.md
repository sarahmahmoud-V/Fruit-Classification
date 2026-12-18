# 🍎 Fruit Classifier

A Streamlit web app that classifies a photo of a fruit as **Apple, Banana, Orange, Mango or Grape**.
It uses classic computer vision (OpenCV color, shape and HOG features) and a **Logistic Regression** classifier from scikit-learn - no deep learning.

## Table of contents

1. [Project overview](#project-overview)
2. [Technologies used](#technologies-used)
3. [Dataset](#dataset)
4. [Classes](#classes)
5. [Feature extraction](#feature-extraction)
6. [Project structure](#project-structure)
7. [Installation](#installation)
8. [Run locally](#run-locally)
9. [Deploy on Streamlit Community Cloud](#deploy-on-streamlit-community-cloud)
10. [Model and scaler files](#model-and-scaler-files)
11. [Limitations and notes](#limitations-and-notes)

---

## Project overview

1. The user uploads a JPG, JPEG or PNG image.
2. The app separates the fruit from the (white) background.
3. It extracts **1794 numeric features** from the image.
4. The features are standardized with the **same fitted `StandardScaler`** used in training.
5. The trained Logistic Regression model predicts the fruit and, because it supports `predict_proba`, the app also shows a probability for every class.

The app only loads the already-trained model and scaler. It never trains anything and never fits the scaler.

## Technologies used

| Purpose | Library |
|---|---|
| Web interface | Streamlit |
| Image processing | OpenCV (`opencv-python-headless`), Pillow |
| HOG features | scikit-image |
| Model and scaler | scikit-learn (`LogisticRegression`, `StandardScaler`) |
| Loading `.pkl` files | joblib |
| Numerics | NumPy |

## Dataset

The model was trained on the **Fruits-360** dataset (`moltean/fruits`, the **100x100** version): photos of single fruits on a white background, taken from many angles.

Only the folders whose names start with one of the five fruit names were used (for example `Apple Braeburn 1`, `Banana Lady Finger 1`, `Grape Blue 1`) and each folder was mapped to its main fruit class.

| Class | Training images | Test images |
|---|---:|---:|
| Apple | 16,571 | 5,506 |
| Grape | 5,075 | 1,696 |
| Orange | 4,035 | 1,338 |
| Banana | 2,141 | 719 |
| Mango | 916 | 308 |
| **Total** | **28,738** | **9,567** |

The original *Training* split was divided 80% / 20% (stratified, `random_state=42`) into 22,990 images for training and 5,748 for validation. The *Test* split was kept separate.

The classes are imbalanced (Apple is by far the largest), so the final model was trained with `class_weight="balanced"`.

## Classes

1. Apple
2. Banana
3. Orange
4. Mango
5. Grape

> **Label order:** during training the labels were text, so scikit-learn stored them in alphabetical order: `Apple, Banana, Grape, Mango, Orange` (`model.classes_`). This is different from the order in `config/class_names.json`. The app therefore always takes class names from `model.classes_` so probabilities are matched to the correct fruit, and uses `class_names.json` only as a consistency check.

## Feature extraction

All feature code lives in `feature_extraction.py` and is copied **unchanged** from the training notebook. The final vector is built in this exact order:

| Order | Block | Size | How it is computed |
|---|---|---:|---|
| 1 | **Color** | 24 | Image converted to HSV; an 8-bin histogram per channel (H, S, V), computed only inside the fruit mask and normalized with `cv2.normalize` |
| 2 | **Shape** | 6 | From the largest contour of the mask: area ratio, normalized perimeter, circularity, aspect ratio, extent, solidity |
| 3 | **HOG** | 1764 | Grayscale image with the background removed, resized to 64x64, then HOG with 9 orientations, 8x8 pixels per cell, 2x2 cells per block, `L2-Hys` |
| | **Total** | **1794** | 24 + 6 + 1764 |

**Fruit mask:** the image is converted to grayscale and thresholded at **245** (`THRESH_BINARY_INV`), so every nearly-white pixel is background and everything else is fruit.

**Normalization:** the 1794 values are stored as `float32` and passed through `scaler.transform()` (a `StandardScaler` fitted on the 22,990 training images).

At start-up the app checks that the code, `config.json`, the scaler and the model all agree on 1794 features, and it checks the size of each feature block on every prediction.

### One step added in `app.py`

The training images were all square and 100x100. To make uploaded photos look the same, `app.py` first **pads the image with white to a square (it is never stretched) and resizes it to the `image_size` from `config.json` (100x100)**. This happens before the training functions are called. A native 100x100 image goes through unchanged. If you prefer to feed the raw upload to the pipeline, set `MATCH_TRAINING_CANVAS = False` at the top of `app.py`.

## Project structure

```
fruit-classifier/
├── app.py                  # Streamlit application
├── feature_extraction.py   # Feature functions (same as training)
├── requirements.txt        # Python dependencies (versions matter!)
├── README.md
├── models/
│   ├── fruit_model.pkl     # Trained Logistic Regression
│   └── scaler.pkl          # Fitted StandardScaler
└── config/
    ├── class_names.json    # Class names
    └── config.json         # Feature / preprocessing settings
```

## Installation

You need **Python 3.10 - 3.13** (3.12 recommended).

```bash
# 1. Get the project
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install the dependencies
pip install -r requirements.txt
```

> `scikit-learn` is pinned to **1.6.1** because that is the version the `.pkl` files were saved with. Loading them with a different version may show warnings or, in the worst case, give wrong results.

## Run locally

Make sure the `models/` and `config/` folders are next to `app.py`, then:

```bash
streamlit run app.py
```

Open the address shown in the terminal (usually <http://localhost:8501>), upload an image and press **Classify Fruit**.

## Deploy on Streamlit Community Cloud

1. **Push the project to a GitHub repository** (public, or private with access granted to Streamlit). Include `app.py`, `feature_extraction.py`, `requirements.txt`, `models/` and `config/`. Both `.pkl` files are small, so Git LFS is not needed.
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. Click **Create app** and choose your repository and branch.
4. Set **Main file path** to `app.py`.
5. Open **Advanced settings** and select **Python 3.12** (any version from 3.10 to 3.13 works with the pinned scikit-learn).
6. Click **Deploy**. The first start takes a few minutes while the packages install.

Notes for deployment:

- `requirements.txt` uses **`opencv-python-headless`** on purpose. The regular `opencv-python` package needs desktop graphics libraries that the cloud server does not have and fails to import.
- The model is loaded with `st.cache_resource`, so it is read from disk once per server process, not on every click.
- Any `git push` to the branch redeploys the app automatically.

## Model and scaler files

| File | Description |
|---|---|
| `models/fruit_model.pkl` | `LogisticRegression` (`C=1.0`, `lbfgs`, `max_iter=1000`, `class_weight="balanced"`, `random_state=42`), 1794 input features, 5 classes. Saved with scikit-learn 1.6.1. |
| `models/scaler.pkl` | `StandardScaler` fitted **only on the 22,990 training images** (the 80% split). Saved with scikit-learn 1.6.1. Used with `.transform()` only. |
| `config/class_names.json` | The five class names (used as a consistency check; label order comes from the model). |
| `config/config.json` | Image size, feature layout and order, HOG and segmentation settings, total feature count (1794). |

Both files are loaded with `joblib.load`. **Only load `.pkl` files from sources you trust** - pickle files can run code when loaded.

## Limitations and notes

- **White background required.** Segmentation treats near-white pixels (gray value above 245) as background. Photos with cluttered or colored backgrounds, shadows, or white/very bright fruit will be segmented badly and give unreliable predictions.
- **Domain gap.** The training images are clean studio-style photos from Fruits-360. Real-world photos (different lighting, several fruits, hands, plates) can be misclassified even when the model shows high confidence.
- **Only five classes, no "unknown" option.** Any image, even a non-fruit object, is assigned to one of the five fruits, sometimes with a very high probability. Probabilities show the model's confidence, not proof that the image contains a fruit.
- **One fruit per image.** Shape features use only the largest object in the image.
- **Imbalanced data.** Apple makes up more than half of the data and Mango only about 3%, so Mango is the hardest class. Class weights reduce, but do not remove, this effect.
- **Classic machine learning.** Hand-crafted features plus Logistic Regression are lightweight and easy to understand, but are less robust than a CNN.
- **Accuracy figures are not included here** because the supplied notebooks do not contain saved evaluation outputs. Run the evaluation cells in `model.ipynb` to obtain them for your own report.
- **Image upload only** - there is no webcam or video streaming.
- Uploads are limited to 10 MB (`MAX_UPLOAD_MB` in `app.py`).
