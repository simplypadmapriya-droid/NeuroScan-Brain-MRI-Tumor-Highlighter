
import cv2
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

CSV_PATH = BASE_DIR / "dataset_splits.csv"
MODEL_PATH = BASE_DIR / "neuroscan_model.pkl"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

PATIENT_RESULTS_PATH = (
    OUTPUT_DIR / "test_patient_results.csv"
)

SUMMARY_PATH = (
    OUTPUT_DIR / "test_summary.csv"
)

# --------------------------------------------------
# 2. FEATURE EXTRACTION
# Must match training exactly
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
# 3. POST-PROCESSING
# --------------------------------------------------

def refine_prediction(probability_map, valid):

    prediction = (
        probability_map >= 0.90
    ).astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)

    prediction = cv2.morphologyEx(
        prediction,
        cv2.MORPH_OPEN,
        kernel
    )

    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            prediction,
            connectivity=8
        )
    )

    filtered = np.zeros_like(prediction)

    for label in range(1, count):

        area = stats[label, cv2.CC_STAT_AREA]

        if area >= 100:
            filtered[labels == label] = 1

    return filtered.astype(bool) & valid


# --------------------------------------------------
# 4. METRICS
# --------------------------------------------------

def calculate_metrics(tp, fp, fn, tn):

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0
    )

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
# 5. LOAD MODEL AND TEST SPLIT
# --------------------------------------------------

print("\n--- NEUROSCAN FINAL TEST EVALUATION ---")

if not CSV_PATH.exists():
    raise FileNotFoundError(CSV_PATH)

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]

if list(saved_data["feature_names"]) != FEATURE_NAMES:
    raise ValueError("Feature names do not match the model.")

df = pd.read_csv(CSV_PATH)

test_df = df[df["split"] == "test"].copy()

if test_df.empty:
    raise ValueError("No test images found.")

print("Test MRI slices:", len(test_df))
print("Test patients:", test_df["patient_id"].nunique())
print("Model loaded successfully.")

# Confirm patient split integrity.

if set(test_df["patient_id"]) & set(saved_data["training_patients"]):
    raise ValueError("Patient leakage with training set detected.")

if set(test_df["patient_id"]) & set(saved_data["validation_patients"]):
    raise ValueError("Patient leakage with validation set detected.")


# --------------------------------------------------
# 6. EVALUATE EACH TEST PATIENT
# --------------------------------------------------

patient_results = []

total_counts = {
    "TP": 0,
    "FP": 0,
    "FN": 0,
    "TN": 0
}

processed_slices = 0
skipped_slices = 0

for patient_id, patient_df in test_df.groupby("patient_id"):

    patient_counts = {
        "TP": 0,
        "FP": 0,
        "FN": 0,
        "TN": 0
    }

    for _, row in patient_df.iterrows():

        bgr = cv2.imread(
            str(row["mri_path"]),
            cv2.IMREAD_COLOR
        )

        mask_image = cv2.imread(
            str(row["mask_path"]),
            cv2.IMREAD_GRAYSCALE
        )

        if bgr is None or mask_image is None:
            print("Skipping unreadable MRI:", row["mri_path"])
            skipped_slices += 1
            continue

        rgb = cv2.cvtColor(
            bgr, cv2.COLOR_BGR2RGB
        )

        if rgb.shape[:2] != mask_image.shape:
            raise ValueError(
                "MRI and mask dimensions differ: "
                + str(row["mri_path"])
            )

        valid = np.any(rgb > 0, axis=2)

        ground_truth = (
            (mask_image > 0) & valid
        )

        features = extract_features(rgb)

        probabilities = model.predict_proba(
            features
        )[:, 1]

        probability_map = probabilities.reshape(
            rgb.shape[:2]
        )

        prediction = refine_prediction(
            probability_map,
            valid
        )

        patient_counts["TP"] += int(
            np.sum(prediction & ground_truth)
        )

        patient_counts["FP"] += int(
            np.sum(prediction & ~ground_truth & valid)
        )

        patient_counts["FN"] += int(
            np.sum(~prediction & ground_truth)
        )

        patient_counts["TN"] += int(
            np.sum(~prediction & ~ground_truth & valid)
        )

        processed_slices += 1

    metrics = calculate_metrics(
        patient_counts["TP"],
        patient_counts["FP"],
        patient_counts["FN"],
        patient_counts["TN"]
    )

    patient_results.append({
        "patient_id": patient_id,
        "slices_evaluated": len(patient_df),
        **metrics
    })

    for key in total_counts:
        total_counts[key] += patient_counts[key]

    print(
        f"Completed patient: {patient_id} | "
        f"Dice: {metrics['Dice']:.4f}"
    )


# --------------------------------------------------
# 7. AGGREGATE TEST RESULTS
# --------------------------------------------------

overall = calculate_metrics(
    total_counts["TP"],
    total_counts["FP"],
    total_counts["FN"],
    total_counts["TN"]
)

patient_df_results = pd.DataFrame(patient_results)

patient_df_results.to_csv(
    PATIENT_RESULTS_PATH,
    index=False
)

mean_patient_dice = (
    patient_df_results["Dice"].mean()
)

median_patient_dice = (
    patient_df_results["Dice"].median()
)

mean_patient_precision = (
    patient_df_results["Precision"].mean()
)

mean_patient_recall = (
    patient_df_results["Recall"].mean()
)

summary = pd.DataFrame([{
    **overall,
    "Mean_patient_Dice": mean_patient_dice,
    "Median_patient_Dice": median_patient_dice,
    "Mean_patient_Precision": mean_patient_precision,
    "Mean_patient_Recall": mean_patient_recall,
    "Test_patients": len(patient_df_results),
    "Processed_slices": processed_slices,
    "Skipped_slices": skipped_slices
}])

summary.to_csv(
    SUMMARY_PATH,
    index=False
)


# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\n--- FINAL TEST RESULTS: PIXEL-LEVEL ---")

for metric, value in overall.items():

    if metric in ["TP", "FP", "FN", "TN"]:
        print(f"{metric}: {value:,}")
    else:
        print(f"{metric}: {value:.4f}")

print("\n--- PATIENT-LEVEL RESULTS ---")

print(
    "Mean patient Dice:",
    round(mean_patient_dice, 4)
)

print(
    "Median patient Dice:",
    round(median_patient_dice, 4)
)

print(
    "Mean patient Precision:",
    round(mean_patient_precision, 4)
)

print(
    "Mean patient Recall:",
    round(mean_patient_recall, 4)
)

print("\n--- EVALUATION DETAILS ---")

print("Patients evaluated:", len(patient_df_results))
print("Slices processed:", processed_slices)
print("Slices skipped:", skipped_slices)

print("\n--- FILES SAVED ---")

print("Patient results:", PATIENT_RESULTS_PATH)
print("Summary:", SUMMARY_PATH)

print("\n--- NEUROSCAN TEST EVALUATION COMPLETED ---")
