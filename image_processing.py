
import cv2
import numpy as np


def detect_candidate_regions(mri_image):

    image = mri_image.astype(np.float32)

    valid_pixels = image[image > 0]

    if valid_pixels.size == 0:
        raise ValueError("The MRI image contains no usable pixels.")

    low = np.percentile(valid_pixels, 1)
    high = np.percentile(valid_pixels, 99)

    if high <= low:
        raise ValueError("The MRI image has insufficient intensity variation.")

    normalized = np.clip(
        (image - low) / (high - low), 0, 1
    )

    image_uint8 = (normalized * 255).astype(np.uint8)

    brain_pixels = image_uint8[image_uint8 > 0]

    threshold, _ = cv2.threshold(
        brain_pixels.reshape(-1, 1),
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    _, otsu_mask = cv2.threshold(
        image_uint8,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    otsu_mask[image_uint8 == 0] = 0

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (7, 7)
    )

    final_mask = cv2.morphologyEx(
        otsu_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    overlay = cv2.cvtColor(
        image_uint8, cv2.COLOR_GRAY2RGB
    )

    selected = final_mask > 0

    overlay[selected] = (
        0.5 * overlay[selected]
        + 0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    return image_uint8, final_mask, overlay, threshold
