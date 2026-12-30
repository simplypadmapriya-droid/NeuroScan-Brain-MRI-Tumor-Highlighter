
import os
import time
import joblib
import cv2
import numpy as np
import pandas as pd

from PIL import Image
from sklearn.ensemble import RandomForestClassifier


BASE_DIR = r"C:\Users\PK\OneDrive\Desktop\Brain_MRI_Tumor_Highlighter"

CSV_PATH = os.path.join(BASE_DIR, "dataset_splits.csv")
MODEL_PATH = os.path.join(BASE_DIR, "neuroscan_model.pkl")

RANDOM_STATE = 42
SAMPLES_PER_CLASS = 100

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

        local_square_mean = cv2.blur(channel * channel, (9, 9))

        local_variance = np.maximum(
            local_square_mean - local_mean * local_mean, 0
        )

        local_std = np.sqrt(local_variance)

        gradient_x = cv2.Sobel(
            channel, cv2.CV_32F, 1, 0, ksize=3
        )

        gradient_y = cv2.Sobel(
            channel, cv2.CV_32F, 0, 1, ksize=3
        )

        gradient = np.sqrt(gradient_x ** 2 + gradient_y ** 2)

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


print("\n--- NEUROSCAN MODEL TRAINING ---\n")

df = pd.read_csv(CSV_PATH)

required_columns = ["patient_id", "mri_path", "mask_path", "split"]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(
        f"Missing CSV columns: {missing}. Available: {list(df.columns)}"
    )

train_df = df[
    df["split"].astype(str).str.lower() == "train"
].copy()

validation_df = df[
    df["split"].astype(str).str.lower().isin(["validation", "val"])
].copy()

test_df = df[
    df["split"].astype(str).str.lower() == "test"
].copy()

if train_df.empty:
    raise ValueError("No training records found.")

train_patients = set(train_df["patient_id"].astype(str))
validation_patients = set(validation_df["patient_id"].astype(str))
test_patients = set(test_df["patient_id"].astype(str))

if train_patients & validation_patients:
    raise ValueError("Patient leakage between training and validation.")

if train_patients & test_patients:
    raise ValueError("Patient leakage between training and test.")

if validation_patients & test_patients:
    raise ValueError("Patient leakage between validation and test.")

print("Training MRI slices:", len(train_df))
print("Training patients:", len(train_patients))
print("Validation patients:", len(validation_patients))
print("Test patients:", len(test_patients))
print("Patient leakage check: PASSED")

X_samples = []
y_samples = []

rng = np.random.default_rng(RANDOM_STATE)

total_positive = 0
total_negative = 0

start_time = time.time()

print("\nExtracting training features...\n")

for image_number, (_, row) in enumerate(train_df.iterrows(), start=1):

    image_path = row["mri_path"]
    mask_path = row["mask_path"]

    if not os.path.exists(image_path):
        raise FileNotFoundError(image_path)

    if not os.path.exists(mask_path):
        raise FileNotFoundError(mask_path)

    rgb = np.array(Image.open(image_path).convert("RGB"))
    mask = np.array(Image.open(mask_path).convert("L"))

    if rgb.shape[:2] != mask.shape[:2]:
        raise ValueError(f"MRI and mask dimensions differ: {image_path}")

    valid = np.any(rgb > 0, axis=2)
    ground_truth = mask > 127

    features = extract_features(rgb)

    positive_indices = np.flatnonzero(
        (ground_truth & valid).ravel()
    )

    negative_indices = np.flatnonzero(
        (valid & ~ground_truth).ravel()
    )

    if len(positive_indices) > 0:

        count = min(SAMPLES_PER_CLASS, len(positive_indices))

        selected = rng.choice(
            positive_indices, size=count, replace=False
        )

        X_samples.append(features[selected])
        y_samples.append(np.ones(count, dtype=np.uint8))

        total_positive += count

    if len(negative_indices) > 0:

        count = min(SAMPLES_PER_CLASS, len(negative_indices))

        selected = rng.choice(
            negative_indices, size=count, replace=False
        )

        X_samples.append(features[selected])
        y_samples.append(np.zeros(count, dtype=np.uint8))

        total_negative += count

    if image_number % 100 == 0 or image_number == len(train_df):
        print(f"Processed {image_number}/{len(train_df)} training slices")


print("\nCombining training samples...")

X_train = np.vstack(X_samples)
y_train = np.concatenate(y_samples)

print("Training feature matrix:", X_train.shape)
print("Positive samples:", total_positive)
print("Negative samples:", total_negative)

if len(np.unique(y_train)) < 2:
    raise ValueError("Training requires both positive and negative samples.")

if X_train.shape[1] != len(FEATURE_NAMES):
    raise ValueError("Feature count mismatch.")

print("\nTraining Random Forest classifier...\n")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=18,
    min_samples_leaf=3,
    max_features="sqrt",
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=RANDOM_STATE
)

model.fit(X_train, y_train)

print("\n--- TRAINING COMPLETED ---")
print("Model type:", type(model))
print("Model classes:", model.classes_)
print("Feature count:", model.n_features_in_)

print("\nFeature importance:\n")

importance_order = np.argsort(model.feature_importances_)[::-1]

for index in importance_order:
    print(
        f"{FEATURE_NAMES[index]} : "
        f"{model.feature_importances_[index]:.5f}"
    )

saved_data = {
    "model": model,
    "feature_names": FEATURE_NAMES,
    "training_patients": sorted(train_patients),
    "validation_patients": sorted(validation_patients),
    "test_patients": sorted(test_patients),
    "random_state": RANDOM_STATE
}

joblib.dump(saved_data, MODEL_PATH)

elapsed_minutes = (time.time() - start_time) / 60

print("\nModel saved:", MODEL_PATH)
print("Elapsed minutes:", round(elapsed_minutes, 2))
print("\n--- NEUROSCAN TRAINING COMPLETED ---")
