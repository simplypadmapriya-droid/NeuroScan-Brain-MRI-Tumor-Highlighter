
import os
import json
import cv2
import joblib
import numpy as np
import pandas as pd

from PIL import Image


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = r"C:\Users\PK\OneDrive\Desktop\Brain_MRI_Tumor_Highlighter"

CSV_PATH = os.path.join(BASE_DIR, "dataset_splits.csv")
MODEL_PATH = os.path.join(BASE_DIR, "neuroscan_model.pkl")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

FEATURE_NAMES = [
    "red_intensity", "red_local_mean", "red_local_std", "red_gradient",
    "green_intensity", "green_local_mean", "green_local_std", "green_gradient",
    "blue_intensity", "blue_local_mean", "blue_local_std", "blue_gradient",
    "x_position", "y_position"
]

THRESHOLDS = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.40, 0.50, 0.60, 0.70, 0.80
]


# ============================================================
# 2. FEATURE EXTRACTION
#    MUST MATCH TRAINING CODE EXACTLY
# ============================================================

def extract_features(rgb):

    image = rgb.astype(np.float32) / 255.0

    height, width, _ = image.shape

    channel_features = []

    for channel_index in range(3):

        channel = image[:, :, channel_index]

        local_mean = cv2.blur(channel, (9, 9))

        local_square_mean = cv2.blur(
            channel * channel,
            (9, 9)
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

    return np.column_stack(channel_features).astype(np.float32)


# ============================================================
# 3. LOAD MODEL
# ============================================================

print("\n--- NEUROSCAN MODEL VALIDATION ---\n")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model not found. Run train_model.py first."
    )

saved_data = joblib.load(MODEL_PATH)

if not isinstance(saved_data, dict) or "model" not in saved_data:
    raise ValueError(
        "Unexpected model file format. Retrain using the corrected train_model.py."
    )

model = saved_data["model"]

if list(saved_data["feature_names"]) != FEATURE_NAMES:
    raise ValueError("Feature names or order do not match.")

if model.n_features_in_ != len(FEATURE_NAMES):
    raise ValueError("Model feature count mismatch.")

if 1 not in model.classes_:
    raise ValueError("Tumour class 1 not found.")

positive_class_index = list(model.classes_).index(1)

print("Model loaded:", type(model))
print("Model classes:", model.classes_)
print("Model feature count:", model.n_features_in_)


# ============================================================
# 4. LOAD VALIDATION DATA
# ============================================================

df = pd.read_csv(CSV_PATH)

required_columns = [
    "patient_id",
    "mri_path",
    "mask_path",
    "split"
]

missing = [
    c for c in required_columns
    if c not in df.columns
]

if missing:
    raise ValueError(
        f"Missing CSV columns: {missing}. Available: {list(df.columns)}"
    )

validation_df = df[
    df["split"].astype(str).str.lower().isin(
        ["validation", "val"]
    )
].copy()

if validation_df.empty:
    raise ValueError("No validation records found.")

print("Validation MRI slices:", len(validation_df))
print(
    "Validation patients:",
    validation_df["patient_id"].nunique()
)


# ============================================================
# 5. INITIALIZE METRIC ACCUMULATORS
# ============================================================

total_tp = {t: 0 for t in THRESHOLDS}
total_fp = {t: 0 for t in THRESHOLDS}
total_fn = {t: 0 for t in THRESHOLDS}
total_tn = {t: 0 for t in THRESHOLDS}

diagnostic_printed = False


# ============================================================
# 6. VALIDATION LOOP
# ============================================================

for image_number, (_, row) in enumerate(
    validation_df.iterrows(),
    start=1
):

    mri_path = row["mri_path"]
    mask_path = row["mask_path"]

    if not os.path.exists(mri_path):
        raise FileNotFoundError(mri_path)

    if not os.path.exists(mask_path):
        raise FileNotFoundError(mask_path)

    rgb = np.array(
        Image.open(mri_path).convert("RGB")
    )

    mask = np.array(
        Image.open(mask_path).convert("L")
    )

    if rgb.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"MRI and mask dimensions differ: {mri_path}"
        )

    height, width = rgb.shape[:2]

    valid = np.any(rgb > 0, axis=2)

    ground_truth = mask > 127

    features = extract_features(rgb)

    probabilities = np.zeros(
        height * width,
        dtype=np.float32
    )

    chunk_size = 20000

    for start in range(0, len(features), chunk_size):

        end = min(start + chunk_size, len(features))

        chunk_probabilities = model.predict_proba(
            features[start:end]
        )

        probabilities[start:end] = (
            chunk_probabilities[:, positive_class_index]
        )

    probability_map = probabilities.reshape(height, width)

    # Print first tumour-positive MRI diagnostic
    if (
        not diagnostic_printed
        and np.sum(ground_truth & valid) > 0
    ):

        valid_probabilities = probability_map[valid]

        print("\n--- SINGLE MRI DIAGNOSTIC ---")
        print("MRI:", os.path.basename(mri_path))
        print("Image shape:", rgb.shape)

        print(
            "Ground-truth tumour pixels:",
            int(np.sum(ground_truth & valid))
        )

        print(
            "Valid image pixels:",
            int(np.sum(valid))
        )

        print(
            "Probability minimum:",
            float(np.min(valid_probabilities))
        )

        print(
            "Probability maximum:",
            float(np.max(valid_probabilities))
        )

        print(
            "Probability mean:",
            float(np.mean(valid_probabilities))
        )

        diagnostic_printed = True

    # Evaluate every threshold
    for threshold in THRESHOLDS:

        predicted = (
            (probability_map >= threshold) & valid
        )

        tp = int(np.sum(predicted & ground_truth & valid))
        fp = int(np.sum(predicted & ~ground_truth & valid))
        fn = int(np.sum(~predicted & ground_truth & valid))
        tn = int(np.sum(~predicted & ~ground_truth & valid))

        total_tp[threshold] += tp
        total_fp[threshold] += fp
        total_fn[threshold] += fn
        total_tn[threshold] += tn

    if (
        image_number % 25 == 0
        or image_number == len(validation_df)
    ):

        print(
            f"Processed {image_number}/"
            f"{len(validation_df)} validation slices"
        )


# ============================================================
# 7. CALCULATE METRICS
# ============================================================

print("\n--- VALIDATION RESULTS ---\n")

results = []

for threshold in THRESHOLDS:

    tp = total_tp[threshold]
    fp = total_fp[threshold]
    fn = total_fn[threshold]
    tn = total_tn[threshold]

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

    results.append({
        "Threshold": threshold,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": precision,
        "Recall": recall,
        "Dice": dice,
        "IoU": iou
    })


results_df = pd.DataFrame(results)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ============================================================
# 8. SELECT BEST VALIDATION THRESHOLD
# ============================================================

best_result = results_df.loc[
    results_df["Dice"].idxmax()
]

best_threshold = float(best_result["Threshold"])

print("\n--- BEST VALIDATION THRESHOLD ---")

print("Threshold:", best_threshold)
print("Dice:", best_result["Dice"])
print("IoU:", best_result["IoU"])
print("Precision:", best_result["Precision"])
print("Recall:", best_result["Recall"])


# ============================================================
# 9. SAVE VALIDATION RESULTS
# ============================================================

results_path = os.path.join(
    OUTPUT_DIR,
    "validation_results.csv"
)

threshold_path = os.path.join(
    OUTPUT_DIR,
    "best_threshold.json"
)

results_df.to_csv(results_path, index=False)

threshold_data = {
    "best_threshold": best_threshold,
    "dice": float(best_result["Dice"]),
    "iou": float(best_result["IoU"]),
    "precision": float(best_result["Precision"]),
    "recall": float(best_result["Recall"])
}

with open(threshold_path, "w") as file:
    json.dump(threshold_data, file, indent=4)

print("\n--- VALIDATION COMPLETED ---")
print("Results saved:", results_path)
print("Threshold saved:", threshold_path)
