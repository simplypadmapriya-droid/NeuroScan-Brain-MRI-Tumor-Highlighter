
from pathlib import Path
from PIL import Image
import csv
import random

DATASET_ROOT = Path(
    r"C:\Users\PK\OneDrive\Desktop\Brain_MRI_OpenCV_Project\dataset\raw\kaggle_3m"
)

OUTPUT_FILE = Path("dataset_splits.csv")

random.seed(42)

pairs = []
invalid_pairs = []
positive_masks = 0

for mask_path in DATASET_ROOT.rglob("*_mask.*"):

    image_path = mask_path.with_name(
        mask_path.stem.removesuffix("_mask") + mask_path.suffix
    )

    if not image_path.exists():
        continue

    try:
        with Image.open(image_path) as mri:
            mri_size = mri.size
            mri_mode = mri.mode

        with Image.open(mask_path) as mask:
            mask_size = mask.size
            mask_array = mask.convert("L")
            has_tumour = mask_array.getbbox() is not None

        if mri_size != mask_size or mri_mode != "RGB":
            invalid_pairs.append(image_path.name)
            continue

        if has_tumour:
            positive_masks += 1

        pairs.append({
            "patient_id": image_path.parent.name,
            "mri_path": str(image_path.resolve()),
            "mask_path": str(mask_path.resolve()),
            "has_tumour": int(has_tumour)
        })

    except Exception as error:
        invalid_pairs.append(f"{image_path.name}: {error}")

patient_ids = sorted(set(p["patient_id"] for p in pairs))
random.shuffle(patient_ids)

test_count = round(len(patient_ids) * 0.15)
validation_count = round(len(patient_ids) * 0.15)

test_patients = set(patient_ids[:test_count])
validation_patients = set(
    patient_ids[test_count:test_count + validation_count]
)
training_patients = set(
    patient_ids[test_count + validation_count:]
)

for pair in pairs:
    patient = pair["patient_id"]

    if patient in training_patients:
        pair["split"] = "train"
    elif patient in validation_patients:
        pair["split"] = "validation"
    else:
        pair["split"] = "test"

with open(OUTPUT_FILE, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "patient_id",
            "mri_path",
            "mask_path",
            "has_tumour",
            "split"
        ]
    )
    writer.writeheader()
    writer.writerows(pairs)

print("\n--- DATASET PREPARATION RESULTS ---")
print("Valid MRI-mask pairs:", len(pairs))
print("Invalid pairs:", len(invalid_pairs))
print("Patients:", len(patient_ids))
print("Training patients:", len(training_patients))
print("Validation patients:", len(validation_patients))
print("Testing patients:", len(test_patients))
print("Slices with non-empty masks:", positive_masks)
print("Saved split file:", OUTPUT_FILE.resolve())

print("\n--- SLICE DISTRIBUTION ---")

for split in ["train", "validation", "test"]:
    count = sum(1 for p in pairs if p["split"] == split)
    print(split, ":", count)

print("\n--- PATIENT LEAKAGE CHECK ---")
print("Train/validation overlap:",
      len(training_patients & validation_patients))
print("Train/test overlap:",
      len(training_patients & test_patients))
print("Validation/test overlap:",
      len(validation_patients & test_patients))
