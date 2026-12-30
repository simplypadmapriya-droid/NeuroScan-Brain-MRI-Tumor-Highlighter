
from pathlib import Path

DATASET_ROOT = Path(
    r"C:\Users\PK\OneDrive\Desktop\Brain_MRI_OpenCV_Project\dataset\raw\kaggle_3m"
)

image_extensions = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}

pairs = []
unmatched_masks = []

for mask_path in DATASET_ROOT.rglob("*_mask.*"):

    if mask_path.suffix.lower() not in image_extensions:
        continue

    image_name = mask_path.stem.removesuffix("_mask")
    image_path = mask_path.with_name(
        image_name + mask_path.suffix
    )

    if image_path.exists():
        pairs.append((image_path, mask_path))
    else:
        unmatched_masks.append(mask_path)

patients = set(
    image_path.parent.name for image_path, mask_path in pairs
)

print("\n--- DATASET SCAN RESULTS ---")
print("Dataset folder exists:", DATASET_ROOT.exists())
print("Matched MRI-mask pairs:", len(pairs))
print("Patient folders:", len(patients))
print("Unmatched masks:", len(unmatched_masks))

print("\n--- FIRST 5 MATCHED PAIRS ---")

for image_path, mask_path in pairs[:5]:
    print("MRI:", image_path.name)
    print("Mask:", mask_path.name)
    print()

print("--- PATIENT FOLDER EXAMPLES ---")
for patient in sorted(patients)[:10]:
    print(patient)
