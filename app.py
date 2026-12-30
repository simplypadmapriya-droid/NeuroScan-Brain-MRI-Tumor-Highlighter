
import streamlit as st
import cv2
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image


# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="NeuroScan | Brain MRI Analysis",
    page_icon="🧠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "neuroscan_model.pkl"

THRESHOLD = 0.90
MINIMUM_AREA = 100


# ==================================================
# 2. FEATURE EXTRACTION
# ==================================================

FEATURE_NAMES = [
    "red_intensity", "red_local_mean", "red_local_std", "red_gradient",
    "green_intensity", "green_local_mean", "green_local_std", "green_gradient",
    "blue_intensity", "blue_local_mean", "blue_local_std", "blue_gradient",
    "x_position", "y_position"
]


def extract_features(rgb):

    image = rgb.astype(np.float32) / 255.0

    height, width, _ = image.shape

    channel_features = []

    for channel_index in range(3):

        channel = image[:, :, channel_index]

        local_mean = cv2.blur(channel, (9, 9))

        local_square_mean = cv2.blur(
            channel * channel, (9, 9)
        )

        local_variance = np.maximum(
            local_square_mean - local_mean * local_mean,
            0
        )

        local_std = np.sqrt(local_variance)

        gradient_x = cv2.Sobel(
            channel, cv2.CV_32F, 1, 0, ksize=3
        )

        gradient_y = cv2.Sobel(
            channel, cv2.CV_32F, 0, 1, ksize=3
        )

        gradient = np.sqrt(
            gradient_x ** 2 + gradient_y ** 2
        )

        channel_features.extend([
            channel.ravel(),
            local_mean.ravel(),
            local_std.ravel(),
            gradient.ravel()
        ])

    x_coordinates, y_coordinates = np.meshgrid(
        np.linspace(0, 1, width, dtype=np.float32),
        np.linspace(0, 1, height, dtype=np.float32)
    )

    channel_features.extend([
        x_coordinates.ravel(),
        y_coordinates.ravel()
    ])

    return np.column_stack(
        channel_features
    ).astype(np.float32)


# ==================================================
# 3. LOAD MODEL
# ==================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    saved_data = joblib.load(MODEL_PATH)

    if list(saved_data["feature_names"]) != FEATURE_NAMES:
        raise ValueError(
            "Model feature names do not match the application."
        )

    return saved_data


# ==================================================
# 4. PREDICTION AND UNCERTAINTY
# ==================================================

def analyse_mri(rgb, model):

    height, width, _ = rgb.shape

    valid = np.any(rgb > 0, axis=2)

    features = extract_features(rgb)

    probabilities = model.predict_proba(
        features
    )[:, 1]

    probability_map = probabilities.reshape(
        height, width
    )

    probability_map[~valid] = 0

    # Individual decision tree predictions
    tree_predictions = []

    for tree in model.estimators_:

        tree_probabilities = tree.predict_proba(features)

        class_index = np.where(
            tree.classes_ == 1
        )[0]

        if len(class_index) == 0:

            tree_prediction = np.zeros(
                len(features), dtype=np.float32
            )

        else:

            tree_prediction = tree_probabilities[
                :, class_index[0]
            ]

        tree_predictions.append(tree_prediction)

    tree_predictions = np.asarray(
        tree_predictions,
        dtype=np.float32
    )

    uncertainty_map = np.std(
        tree_predictions, axis=0
    ).reshape(height, width)

    uncertainty_map[~valid] = 0

    # Thresholding
    prediction = (
        probability_map >= THRESHOLD
    ).astype(np.uint8)

    # Morphological opening
    kernel = np.ones((3, 3), np.uint8)

    prediction = cv2.morphologyEx(
        prediction,
        cv2.MORPH_OPEN,
        kernel
    )

    # Connected-component filtering
    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            prediction,
            connectivity=8
        )
    )

    filtered = np.zeros_like(prediction)

    for label in range(1, count):

        area = stats[
            label, cv2.CC_STAT_AREA
        ]

        if area >= MINIMUM_AREA:
            filtered[labels == label] = 1

    filtered = filtered.astype(bool) & valid

    # Red overlay
    overlay = rgb.copy()

    red_layer = np.zeros_like(rgb)
    red_layer[:, :, 0] = 255

    overlay[filtered] = (
        0.45 * rgb[filtered] +
        0.55 * red_layer[filtered]
    ).astype(np.uint8)

    return {
        "probability": probability_map,
        "uncertainty": uncertainty_map,
        "prediction": filtered,
        "overlay": overlay,
        "valid": valid
    }


# ==================================================
# 5. APPLICATION DESIGN
# ==================================================

st.title("🧠 NeuroScan")

st.subheader(
    "Interpretable and Uncertainty-Aware Brain MRI Tumour Segmentation"
)

st.write(
    "Upload a compatible brain MRI image to generate an "
    "experimental tumour-region prediction using a trained "
    "Random Forest model and OpenCV."
)

st.info(
    "Research prototype only. This application is not "
    "validated for clinical diagnosis or treatment decisions."
)

# Load model

try:

    saved_data = load_model()

    model = saved_data["model"]

    st.success("NeuroScan model loaded successfully.")

except Exception as error:

    st.error(f"Unable to load model: {error}")
    st.stop()


# ==================================================
# 6. MODEL INFORMATION
# ==================================================

with st.expander("Model information"):

    st.write("Algorithm: Random Forest Classifier")

    st.write("Number of trees:", len(model.estimators_))

    st.write("Features:", len(FEATURE_NAMES))

    st.write("Prediction threshold:", THRESHOLD)

    st.write("Minimum component area:", MINIMUM_AREA)

    st.write(
        "Training patients:",
        len(saved_data["training_patients"])
    )

    st.write(
        "Validation patients:",
        len(saved_data["validation_patients"])
    )

    st.write(
        "Test patients:",
        len(saved_data["test_patients"])
    )


# ==================================================
# 7. MRI UPLOAD
# ==================================================

st.header("Upload Brain MRI")

uploaded_file = st.file_uploader(
    "Choose a compatible MRI image",
    type=["png", "jpg", "jpeg", "tif", "tiff"]
)

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        rgb = np.array(image)

        st.subheader("Original MRI")

        st.image(
            rgb,
            caption="Uploaded MRI",
            use_container_width=True
        )

        st.write("Image dimensions:", rgb.shape)

        if st.button(
            "Analyse MRI",
            type="primary",
            use_container_width=True
        ):

            with st.spinner(
                "NeuroScan is analysing the MRI..."
            ):

                result = analyse_mri(rgb, model)

            st.session_state["result"] = result

            st.session_state["original"] = rgb

            st.success("MRI analysis completed.")

    except Exception as error:

        st.error(f"Image processing failed: {error}")


# ==================================================
# 8. DISPLAY RESULTS
# ==================================================

if "result" in st.session_state:

    result = st.session_state["result"]

    original = st.session_state["original"]

    st.divider()

    st.header("Analysis Results")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Tumour Region Prediction")

        st.image(
            result["overlay"],
            caption="Predicted region highlighted in red",
            use_container_width=True
        )

    with col2:

        st.subheader("Binary Prediction Mask")

        st.image(
            result["prediction"].astype(np.uint8) * 255,
            caption="Predicted tumour-region mask",
            clamp=True,
            use_container_width=True
        )

    st.divider()

    st.header("Probability and Uncertainty")

    col3, col4 = st.columns(2)

    with col3:

        st.subheader("Prediction Probability")

        st.image(
            result["probability"],
            caption="Mean Random Forest tumour probability",
            clamp=True,
            use_container_width=True
        )

    with col4:

        st.subheader("Uncertainty Heatmap")

        st.image(
            result["uncertainty"],
            caption="Standard deviation across decision trees",
            clamp=True,
            use_container_width=True
        )

    st.divider()

    st.header("Prediction Summary")

    valid = result["valid"]

    predicted_pixels = int(
        np.sum(result["prediction"])
    )

    uncertainty_values = result["uncertainty"][valid]

    col5, col6, col7 = st.columns(3)

    col5.metric(
        "Predicted pixels",
        f"{predicted_pixels:,}"
    )

    col6.metric(
        "Mean uncertainty",
        f"{np.mean(uncertainty_values):.4f}"
        if uncertainty_values.size else "N/A"
    )

    col7.metric(
        "Maximum uncertainty",
        f"{np.max(uncertainty_values):.4f}"
        if uncertainty_values.size else "N/A"
    )

    st.caption(
        "These are model outputs, not clinical measurements. "
        "Predicted pixels do not establish tumour presence."
    )

    st.divider()

    st.header("Random Forest Feature Importance")

    importance_df = pd.DataFrame({
        "Feature": FEATURE_NAMES,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance", ascending=False
    )

    st.bar_chart(
        importance_df.set_index("Feature")
    )

    st.dataframe(
        importance_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.header("Download Analysis Outputs")

    overlay_bytes = cv2.imencode(
        ".png",
        cv2.cvtColor(
            result["overlay"],
            cv2.COLOR_RGB2BGR
        )
    )[1].tobytes()

    mask_bytes = (
        result["prediction"].astype(np.uint8) * 255
    )

    mask_bytes = cv2.imencode(
        ".png", mask_bytes
    )[1].tobytes()

    probability_bytes = cv2.imencode(
        ".png",
        np.clip(
            result["probability"] * 255,
            0, 255
        ).astype(np.uint8)
    )[1].tobytes()

    uncertainty_bytes = cv2.imencode(
        ".png",
        np.clip(
            result["uncertainty"] * 255,
            0, 255
        ).astype(np.uint8)
    )[1].tobytes()

    download_col1, download_col2 = st.columns(2)

    with download_col1:

        st.download_button(
            "Download red overlay",
            overlay_bytes,
            "neuroscan_overlay.png",
            "image/png"
        )

        st.download_button(
            "Download prediction mask",
            mask_bytes,
            "neuroscan_prediction_mask.png",
            "image/png"
        )

    with download_col2:

        st.download_button(
            "Download probability map",
            probability_bytes,
            "neuroscan_probability.png",
            "image/png"
        )

        st.download_button(
            "Download uncertainty map",
            uncertainty_bytes,
            "neuroscan_uncertainty.png",
            "image/png"
        )


# ==================================================
# 9. FOOTER
# ==================================================

st.divider()

st.caption(
    "NeuroScan | Experimental Biomedical Engineering Research Project"
)
