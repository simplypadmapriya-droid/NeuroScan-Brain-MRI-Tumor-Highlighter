
import cv2
import joblib
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "neuroscan_model.pkl"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_PREFIX = OUTPUT_DIR / "uncertainty"

# --------------------------------------------------
# 2. FEATURE EXTRACTION
# Same pipeline used during training
# --------------------------------------------------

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


# --------------------------------------------------
# 3. LOAD MODEL
# --------------------------------------------------

print("\n--- NEUROSCAN UNCERTAINTY ESTIMATION ---")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]

if list(saved_data["feature_names"]) != FEATURE_NAMES:
    raise ValueError(
        "Model feature names do not match."
    )

print("Random Forest model loaded.")
print("Number of trees:", len(model.estimators_))


# --------------------------------------------------
# 4. SELECT A VALIDATION MRI
# --------------------------------------------------

import pandas as pd

CSV_PATH = BASE_DIR / "dataset_splits.csv"

df = pd.read_csv(CSV_PATH)

validation_df = df[
    df["split"] == "validation"
].copy()

if validation_df.empty:
    raise ValueError("No validation MRI images found.")

# Select a reproducible validation image.
# This is only for inspecting the uncertainty map.

sample = validation_df.iloc[0]

mri_path = str(sample["mri_path"])

print("Selected MRI:", Path(mri_path).name)

bgr = cv2.imread(
    mri_path,
    cv2.IMREAD_COLOR
)

if bgr is None:
    raise FileNotFoundError(mri_path)

rgb = cv2.cvtColor(
    bgr,
    cv2.COLOR_BGR2RGB
)

height, width, _ = rgb.shape

valid = np.any(rgb > 0, axis=2)


# --------------------------------------------------
# 5. PREDICT USING INDIVIDUAL TREES
# --------------------------------------------------

print("\nCalculating individual tree predictions...")

features = extract_features(rgb)

tree_probabilities = []

for tree_number, tree in enumerate(
    model.estimators_, start=1
):

    probabilities = tree.predict_proba(features)

    tumour_class_index = np.where(
        tree.classes_ == 1
    )[0]

    if len(tumour_class_index) == 0:
        tree_probability = np.zeros(
            len(features), dtype=np.float32
        )
    else:
        tree_probability = probabilities[
            :, tumour_class_index[0]
        ]

    tree_probabilities.append(tree_probability)

    if tree_number % 20 == 0:
        print(
            f"Processed {tree_number}/"
            f"{len(model.estimators_)} trees"
        )

tree_probabilities = np.asarray(
    tree_probabilities,
    dtype=np.float32
)

# Mean probability across trees.
mean_probability = np.mean(
    tree_probabilities, axis=0
)

# Standard deviation of probabilities across trees.
uncertainty = np.std(
    tree_probabilities, axis=0
)

probability_map = mean_probability.reshape(
    height, width
)

uncertainty_map = uncertainty.reshape(
    height, width
)

probability_map[~valid] = 0
uncertainty_map[~valid] = 0


# --------------------------------------------------
# 6. APPLY PROVISIONAL REFINED CONFIGURATION
# --------------------------------------------------

prediction = (
    probability_map >= 0.90
).astype(np.uint8)

kernel = np.ones((3, 3), np.uint8)

prediction = cv2.morphologyEx(
    prediction,
    cv2.MORPH_OPEN,
    kernel
)

count, labels, stats, _ = cv2.connectedComponentsWithStats(
    prediction,
    connectivity=8
)

filtered_prediction = np.zeros_like(prediction)

for label in range(1, count):

    area = stats[label, cv2.CC_STAT_AREA]

    if area >= 100:
        filtered_prediction[labels == label] = 1

filtered_prediction = (
    filtered_prediction.astype(bool) & valid
)


# --------------------------------------------------
# 7. CREATE RED OVERLAY
# --------------------------------------------------

overlay = rgb.copy()

red_layer = np.zeros_like(rgb)

red_layer[:, :, 0] = 255

overlay[filtered_prediction] = (
    0.45 * rgb[filtered_prediction]
    + 0.55 * red_layer[filtered_prediction]
).astype(np.uint8)


# --------------------------------------------------
# 8. SAVE VISUAL OUTPUTS
# --------------------------------------------------

uncertainty_path = (
    str(OUTPUT_PREFIX) + "_map.png"
)

overlay_path = (
    str(OUTPUT_PREFIX) + "_overlay.png"
)

probability_path = (
    str(OUTPUT_PREFIX) + "_probability.png"
)

prediction_path = (
    str(OUTPUT_PREFIX) + "_prediction.png"
)

plt.figure(figsize=(7, 6))

plt.imshow(
    uncertainty_map,
    cmap="inferno",
    vmin=0,
    vmax=max(float(uncertainty_map.max()), 1e-6)
)

plt.colorbar(label="Tree probability standard deviation")

plt.title("NeuroScan: Model Uncertainty Map")

plt.axis("off")

plt.tight_layout()

plt.savefig(
    uncertainty_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


cv2.imwrite(
    overlay_path,
    cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
)

cv2.imwrite(
    probability_path,
    (probability_map * 255).astype(np.uint8)
)

cv2.imwrite(
    prediction_path,
    (filtered_prediction * 255).astype(np.uint8)
)


# --------------------------------------------------
# 9. UNCERTAINTY SUMMARY
# --------------------------------------------------

valid_uncertainty = uncertainty_map[valid]

if valid_uncertainty.size == 0:
    raise ValueError("No valid MRI pixels found.")

print("\n--- UNCERTAINTY SUMMARY ---")

print(
    "Mean uncertainty:",
    round(float(np.mean(valid_uncertainty)), 5)
)

print(
    "Median uncertainty:",
    round(float(np.median(valid_uncertainty)), 5)
)

print(
    "Maximum uncertainty:",
    round(float(np.max(valid_uncertainty)), 5)
)

print(
    "High disagreement pixels (std >= 0.20):",
    int(np.sum(valid_uncertainty >= 0.20))
)

print(
    "Predicted tumour pixels:",
    int(np.sum(filtered_prediction))
)

print("\n--- FILES SAVED ---")

print("Uncertainty map:", uncertainty_path)
print("Red overlay:", overlay_path)
print("Probability map:", probability_path)
print("Prediction mask:", prediction_path)

print("\n--- UNCERTAINTY ESTIMATION COMPLETED ---")
