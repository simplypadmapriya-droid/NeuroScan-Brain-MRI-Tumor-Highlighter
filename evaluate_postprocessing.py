
import os
import cv2
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

CSV_PATH = BASE_DIR / "dataset_splits.csv"
MODEL_PATH = BASE_DIR / "neuroscan_model.pkl"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

RESULT_PATH = OUTPUT_DIR / "postprocessing_results.csv"

# --------------------------------------------------
# 2. FEATURE EXTRACTION
# Must match the training pipeline exactly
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
# 3. POST-PROCESSING METHODS
# --------------------------------------------------

def postprocess(mask, method, minimum_area):

    result = mask.astype(np.uint8)

    if method == "opening":
        kernel = np.ones((3, 3), np.uint8)
        result = cv2.morphologyEx(
            result, cv2.MORPH_OPEN, kernel
        )

    elif method == "closing":
        kernel = np.ones((3, 3), np.uint8)
        result = cv2.morphologyEx(
            result, cv2.MORPH_CLOSE, kernel
        )

    elif method == "opening_closing":
        kernel = np.ones((3, 3), np.uint8)

        result = cv2.morphologyEx(
            result, cv2.MORPH_OPEN, kernel
        )

        result = cv2.morphologyEx(
            result, cv2.MORPH_CLOSE, kernel
        )

    if minimum_area > 0:

        count, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                result, connectivity=8
            )
        )

        filtered = np.zeros_like(result)

        for label in range(1, count):

            area = stats[
                label, cv2.CC_STAT_AREA
            ]

            if area >= minimum_area:
                filtered[labels == label] = 1

        result = filtered

    return result.astype(bool)


# --------------------------------------------------
# 4. METRICS
# --------------------------------------------------

def calculate_metrics(tp, fp, fn, tn):

    precision = tp / (tp + fp) if tp + fp else 0

    recall = tp / (tp + fn) if tp + fn else 0

    dice = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn else 0
    )

    iou = (
        tp / (tp + fp + fn)
        if tp + fp + fn else 0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": precision,
        "Recall": recall,
        "Dice": dice,
        "IoU": iou
    }


# --------------------------------------------------
# 5. LOAD MODEL AND VALIDATION DATA
# --------------------------------------------------

print("\n--- NEUROSCAN POST-PROCESSING EXPERIMENT ---")

if not CSV_PATH.exists():
    raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]

if list(saved_data["feature_names"]) != FEATURE_NAMES:
    raise ValueError("Feature names do not match the trained model.")

df = pd.read_csv(CSV_PATH)

validation_df = df[df["split"] == "validation"].copy()

print("Validation MRI slices:", len(validation_df))
print("Model loaded successfully.")

if validation_df.empty:
    raise ValueError("No validation images found in CSV.")


# --------------------------------------------------
# 6. EXPERIMENT SETTINGS
# --------------------------------------------------

THRESHOLDS = [0.70, 0.80, 0.85, 0.90]

METHODS = [
    "none",
    "opening",
    "closing",
    "opening_closing"
]

MINIMUM_AREAS = [0, 25, 50, 100]

# Each configuration is evaluated on the same validation images.

results = []

# --------------------------------------------------
# 7. PROCESS VALIDATION IMAGES
# --------------------------------------------------

for image_number, (_, row) in enumerate(
    validation_df.iterrows(), start=1
):

    mri_path = str(row["mri_path"])
    mask_path = str(row["mask_path"])

    bgr = cv2.imread(mri_path, cv2.IMREAD_COLOR)

    ground_truth_image = cv2.imread(
        mask_path, cv2.IMREAD_GRAYSCALE
    )

    if bgr is None or ground_truth_image is None:
        print("Skipping unreadable image:", mri_path)
        continue

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if rgb.shape[:2] != ground_truth_image.shape:
        raise ValueError(
            f"Image and mask dimensions differ: {mri_path}"
        )

    valid = np.any(rgb > 0, axis=2)

    ground_truth = (
        (ground_truth_image > 0) & valid
    )

    features = extract_features(rgb)

    probabilities = model.predict_proba(features)[:, 1]

    probability_map = probabilities.reshape(
        rgb.shape[:2]
    )

    # Test every threshold and post-processing combination.

    for threshold in THRESHOLDS:

        raw_prediction = (
            (probability_map >= threshold) & valid
        )

        for method in METHODS:

            for minimum_area in MINIMUM_AREAS:

                if method == "none" and minimum_area == 0:

                    prediction = raw_prediction

                else:

                    prediction = postprocess(
                        raw_prediction,
                        method,
                        minimum_area
                    )

                    prediction = prediction & valid

                tp = int(np.sum(prediction & ground_truth))

                fp = int(np.sum(prediction & ~ground_truth & valid))

                fn = int(np.sum(~prediction & ground_truth))

                tn = int(np.sum(~prediction & ~ground_truth & valid))

                results.append({
                    "threshold": threshold,
                    "method": method,
                    "minimum_area": minimum_area,
                    "image": os.path.basename(mri_path),
                    **calculate_metrics(tp, fp, fn, tn)
                })

    if image_number % 50 == 0:
        print(
            f"Processed {image_number}/"
            f"{len(validation_df)} validation images"
        )


# --------------------------------------------------
# 8. SAVE AGGREGATED RESULTS
# --------------------------------------------------

if not results:
    raise RuntimeError("No validation results were generated.")

results_df = pd.DataFrame(results)

summary = (
    results_df
    .groupby(
        ["threshold", "method", "minimum_area"],
        as_index=False
    )
    [["TP", "FP", "FN", "TN"]]
    .sum()
)

summary["Precision"] = (
    summary["TP"] /
    (summary["TP"] + summary["FP"]).replace(0, np.nan)
).fillna(0)

summary["Recall"] = (
    summary["TP"] /
    (summary["TP"] + summary["FN"]).replace(0, np.nan)
).fillna(0)

summary["Dice"] = (
    2 * summary["TP"] /
    (2 * summary["TP"] + summary["FP"] + summary["FN"])
).replace([np.inf, -np.inf], np.nan).fillna(0)

summary["IoU"] = (
    summary["TP"] /
    (summary["TP"] + summary["FP"] + summary["FN"])
).replace([np.inf, -np.inf], np.nan).fillna(0)

summary = summary.sort_values(
    "Dice", ascending=False
)

summary.to_csv(RESULT_PATH, index=False)

# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

print("\n--- TOP 15 POST-PROCESSING CONFIGURATIONS ---")

print(
    summary.head(15).to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n--- BASELINE: THRESHOLD 0.80, NO FILTERING ---")

baseline = summary[
    (summary["threshold"] == 0.80) &
    (summary["method"] == "none") &
    (summary["minimum_area"] == 0)
]

print(baseline.to_string(index=False))

print("\n--- EXPERIMENT COMPLETED ---")
print("Results saved to:", RESULT_PATH)
print("Total configurations tested:", len(summary))
