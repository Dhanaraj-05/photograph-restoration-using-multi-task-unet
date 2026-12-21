import tensorflow as tf
import numpy as np

from PIL import Image, ImageOps
from pathlib import Path
from io import BytesIO

try:
    import cv2                  # optional: only needed for the crack repair step
except ImportError:
    cv2 = None


# ---------- Project Settings ----------

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_DIR / "model" / "best_multitask_unet.keras"

PATCH_SIZE = 128
INFERENCE_STRIDE = 64
BATCH_SIZE = 16                 # patches predicted per model call
LARGE_IMAGE_PIXELS = 4_000_000  # warn above this size (about 2000 x 2000)

# Crack repair settings: (structuring element size, brightness threshold),
# tuned for a photograph about 850 pixels on its longest side and scaled for other sizes.
CRACK_SETTINGS = {
    "Light": (13, 38),
    "Strong": (17, 30),
}


# ---------- Load Trained Model ----------

def load_restoration_model():

    if not MODEL_PATH.is_file() and not MODEL_PATH.is_dir():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )

    return model


# ---------- Full Resolution Prediction ----------

def predict_full_resolution(damaged_image, model, progress_callback=None):

    height, width = damaged_image.shape[:2]

    padded_height = max(PATCH_SIZE, height)
    padded_width = max(PATCH_SIZE, width)

    # Calculate padding required for overlapping patches
    height_remainder = (padded_height - PATCH_SIZE) % INFERENCE_STRIDE
    width_remainder = (padded_width - PATCH_SIZE) % INFERENCE_STRIDE

    if height_remainder != 0:
        padded_height += INFERENCE_STRIDE - height_remainder

    if width_remainder != 0:
        padded_width += INFERENCE_STRIDE - width_remainder

    padded_image = np.pad(
        damaged_image,
        (
            (0, padded_height - height),
            (0, padded_width - width),
            (0, 0)
        ),
        mode="reflect"
    )

    restored_sum = np.zeros(
        (padded_height, padded_width, 3),
        dtype=np.float32
    )

    scratch_sum = np.zeros(
        (padded_height, padded_width),
        dtype=np.float32
    )

    count = np.zeros(
        (padded_height, padded_width),
        dtype=np.float32
    )

    # Top-left corner of every overlapping patch
    positions = [
        (top, left)
        for top in range(0, padded_height - PATCH_SIZE + 1, INFERENCE_STRIDE)
        for left in range(0, padded_width - PATCH_SIZE + 1, INFERENCE_STRIDE)
    ]

    # Predict the patches in batches (much faster than one call per patch)
    for start in range(0, len(positions), BATCH_SIZE):

        batch_positions = positions[start:start + BATCH_SIZE]

        image_batch = np.stack([
            padded_image[top:top + PATCH_SIZE, left:left + PATCH_SIZE, :]
            for top, left in batch_positions
        ])

        predictions = model.predict(
            image_batch,
            verbose=0
        )

        output_by_name = dict(
            zip(model.output_names, predictions)
        )

        restored_batch = output_by_name["restoration_output"]
        scratch_batch = output_by_name["scratch_localization_output"][:, :, :, 0]

        for index, (top, left) in enumerate(batch_positions):

            restored_sum[
                top:top + PATCH_SIZE,
                left:left + PATCH_SIZE,
                :
            ] += restored_batch[index]

            scratch_sum[
                top:top + PATCH_SIZE,
                left:left + PATCH_SIZE
            ] += scratch_batch[index]

            count[
                top:top + PATCH_SIZE,
                left:left + PATCH_SIZE
            ] += 1

        if progress_callback is not None:
            progress_callback(min(start + BATCH_SIZE, len(positions)) / len(positions))

    # Average overlapping predictions
    restored_image = restored_sum / count[:, :, np.newaxis]
    scratch_probability = scratch_sum / count

    # Remove temporary padding
    restored_image = restored_image[:height, :width, :]
    scratch_probability = scratch_probability[:height, :width]

    return restored_image, scratch_probability, len(positions)


# ---------- Image Conversion ----------

def convert_to_png(image_array):

    image_array = np.clip(
        image_array * 255.0,
        0,
        255
    ).astype(np.uint8)

    image = Image.fromarray(image_array)

    image_bytes = BytesIO()

    image.save(
        image_bytes,
        format="PNG"
    )

    return image_bytes.getvalue()


# ---------- Crack Repair (classical, no training needed) ----------

def repair_cracks(image_array, level):
    """Find bright thin cracks and fill them in from the surrounding pixels.

    image_array: float32 RGB image with values from 0 to 1.
    Returns the repaired image and the crack mask (1 = crack pixel).
    """

    base_size, threshold = CRACK_SETTINGS[level]

    height, width = image_array.shape[:2]
    scale = max(height, width) / 850.0

    kernel_size = max(3, int(round(base_size * scale))) | 1
    min_area = max(10, int(round(40 * scale * scale)))
    grow = max(1, int(round(2 * scale)))
    inpaint_radius = max(3, int(round(4 * scale)))

    rgb = np.clip(image_array * 255.0, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # The top-hat transform keeps bright structures thinner than the kernel
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )
    top_hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    mask = (top_hat > threshold).astype(np.uint8)

    # Drop tiny specks, keep only crack-like regions
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )
    large_regions = np.where(stats[1:, cv2.CC_STAT_AREA] >= min_area)[0] + 1
    mask = np.isin(labels, large_regions).astype(np.uint8)

    mask = cv2.dilate(
        mask,
        np.ones((3, 3), np.uint8),
        iterations=grow
    )

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    repaired_bgr = cv2.inpaint(
        bgr,
        mask * 255,
        inpaint_radius,
        cv2.INPAINT_TELEA
    )
    repaired_rgb = cv2.cvtColor(repaired_bgr, cv2.COLOR_BGR2RGB)

    return repaired_rgb.astype(np.float32) / 255.0, mask


# ---------- Before / After Comparison ----------

def make_comparison_image(original_array, restored_array, split_percent):
    """Left of the divider shows the original, right of it the restored photograph."""

    height, width = original_array.shape[:2]
    split_x = int(width * split_percent / 100)

    combined = restored_array.copy()
    combined[:, :split_x, :] = original_array[:, :split_x, :]

    # Thin white divider line (only when the divider is inside the photograph)
    if 0 < split_x < width:
        half_line = max(1, width // 400)
        combined[:, max(0, split_x - half_line):min(width, split_x + half_line + 1), :] = 1.0

    return Image.fromarray(
        (np.clip(combined, 0.0, 1.0) * 255).astype(np.uint8)
    )


