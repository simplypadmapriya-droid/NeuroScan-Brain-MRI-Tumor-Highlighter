
import cv2
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

CSV_PATH = BASE_DIR / "dataset_splits.csv"
MODEL_PATH = BASE_DIR / "neuroscan_model.pkl"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "patient_level_comparison.csv"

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


def remove_small_components(mask, minimum_area=100):

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8
    )

    filtered = np.zeros_like(mask, dtype=np.uint8)

    for label in range(1, count):

        area = stats[label, cv2.CC_STAT_AREA]

        if area >= minimum_area:
            filtered[labels == label] = 1

    return filtered.astype(bool)


def calculate_metrics(tp, fp, fn):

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

    return precision, recall, dice, iou


print("\n--- NEUROSCAN PATIENT-LEVEL VERIFICATION ---")

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]

if list(saved_data["feature_names"]) != FEATURE_NAMES:
    raise ValueError("Model feature names do not match.")

df = pd.read_csv(CSV_PATH)

validation_df = df[df["split"] == "validation"].copy()

if validation_df.empty:
    raise ValueError("No validation images found.")

# Two configurations selected from the previous experiment.
CONFIGURATIONS = {
    "baseline": {
        "threshold": 0.80,
        "opening": False,
        "minimum_area": 0
    },
    "refined": {
        "threshold": 0.90,
        "opening": True,
        "minimum_area": 100
    }
}

patient_counts = {}

for patient_id, patient_df in validation_df.groupby("patient_id"):

    patient_counts[patient_id] = {
        name: {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
        for name in CONFIGURATIONS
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
            print("Skipping unreadable image:", row["mri_path"])
            continue

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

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

        probabilities = model.predict_proba(features)[:, 1]

        probability_map = probabilities.reshape(
            rgb.shape[:2]
        )

        for name, config in CONFIGURATIONS.items():

            prediction = (
                probability_map >= config["threshold"]
            ) & valid

            if config["opening"]:

                kernel = np.ones((3, 3), np.uint8)

                prediction = cv2.morphologyEx(
                    prediction.astype(np.uint8),
                    cv2.MORPH_OPEN,
                    kernel
                ).astype(bool)

            if config["minimum_area"] > 0:

                prediction = remove_small_components(
                    prediction,
                    config["minimum_area"]
                )

            prediction = prediction & valid

            counts = patient_counts[patient_id][name]

            counts["TP"] += int(
                np.sum(prediction & ground_truth)
            )

            counts["FP"] += int(
                np.sum(prediction & ~ground_truth & valid)
            )

            counts["FN"] += int(
                np.sum(~prediction & ground_truth)
            )

            counts["TN"] += int(
                np.sum(~prediction & ~ground_truth & valid)
            )


# Build patient-level results.

rows = []

for patient_id, configurations in patient_counts.items():

    for name, counts in configurations.items():

        precision, recall, dice, iou = calculate_metrics(
            counts["TP"],
            counts["FP"],
            counts["FN"]
        )

        rows.append({
            "patient_id": patient_id,
            "configuration": name,
            "TP": counts["TP"],
            "FP": counts["FP"],
            "FN": counts["FN"],
            "TN": counts["TN"],
            "ground_truth_pixels": (
                counts["TP"] + counts["FN"]
            ),
            "Precision": precision,
            "Recall": recall,
            "Dice": dice,
            "IoU": iou
        })

results = pd.DataFrame(rows)

results.to_csv(OUTPUT_PATH, index=False)

# Show patient-level comparison.

print("\n--- PATIENT-LEVEL RESULTS ---")

for name in CONFIGURATIONS:

    subset = results[
        results["configuration"] == name
    ]

    tumour_patients = subset[
        subset["ground_truth_pixels"] > 0
    ]

    negative_patients = subset[
        subset["ground_truth_pixels"] == 0
    ]

    print(f"\nConfiguration: {name}")

    print("Patients evaluated:", len(subset))

    print("Patients with tumour masks:", len(tumour_patients))

    print("Patients without tumour masks:", len(negative_patients))

    if len(tumour_patients) > 0:

        print(
            "Mean Dice on tumour-positive patients:",
            round(tumour_patients["Dice"].mean(), 4)
        )

        print(
            "Median Dice on tumour-positive patients:",
            round(tumour_patients["Dice"].median(), 4)
        )

        print(
            "Mean precision:",
            round(tumour_patients["Precision"].mean(), 4)
        )

        print(
            "Mean recall:",
            round(tumour_patients["Recall"].mean(), 4)
        )

    print(
        "Total false-positive pixels:",
        int(subset["FP"].sum())
    )

print("\n--- PATIENT-LEVEL COMPARISON COMPLETED ---")
print("Results saved to:", OUTPUT_PATH)
