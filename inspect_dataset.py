
from pathlib import Path
import numpy as np
from PIL import Image

# Change this to the folder containing your MRI and mask files
DATASET_FOLDER = Path(r"C:\Users\PK\OneDrive\Desktop\Brain_MRI_OpenCV_Project\dataset\raw\kaggle_3m\TCGA_CS_4941_19960909")

mri_path = DATASET_FOLDER / "TCGA_CS_4941_19960909_11.tif"
mask_path = DATASET_FOLDER / "TCGA_CS_4941_19960909_11_mask.tif"

for name, path in [("MRI", mri_path), ("MASK", mask_path)]:
    print(f"\n--- {name} INFORMATION ---")

    if not path.exists():
        print("File not found:", path)
        continue

    image = Image.open(path)
    array = np.array(image)

    print("File:", path.name)
    print("Image mode:", image.mode)
    print("Dimensions:", image.size)
    print("Array shape:", array.shape)
    print("Data type:", array.dtype)
    print("Minimum intensity:", array.min())
    print("Maximum intensity:", array.max())

    if name == "MASK":
        print("Unique mask values:", np.unique(array))
        print("Non-zero pixels:", np.count_nonzero(array))

if mri_path.exists() and mask_path.exists():
    mri = np.array(Image.open(mri_path))
    mask = np.array(Image.open(mask_path))

    print("\n--- PAIR CHECK ---")
    print("MRI and mask shapes match:", mri.shape == mask.shape)

if mri_path.exists():
    mri = np.array(Image.open(mri_path))

    print("\n--- MRI CHANNEL ANALYSIS ---")

    for channel in range(mri.shape[2]):
        data = mri[:, :, channel]

        print(f"\nChannel {channel + 1}")
        print("Minimum:", data.min())
        print("Maximum:", data.max())
        print("Mean:", round(float(data.mean()), 2))
        print("Standard deviation:", round(float(data.std()), 2))
        print("Non-zero pixels:", np.count_nonzero(data))

