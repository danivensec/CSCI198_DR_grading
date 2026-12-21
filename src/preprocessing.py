import cv2
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

def load_rgb(image_path):
    """
    Load an image and apply the BiomedCLIP preprocessing.
    """

    return Image.open(image_path).convert("RGB")

def crop_image(image, margin=0.05):
    width, height = image.size

    left = int(width * 0.05)
    top = int(height * 0.05)
    right = int(width * 0.95)
    bottom = int(height * 0.95)

    return image.crop((left, top, right, bottom))

def apply_clahe(image):
    image_np = np.array(image)

    lab = cv2.cvtColor(image_np, cv2.COLOR_RGB2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))

    result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    return Image.fromarray(result)

def apply_segmentation(image):
    image_np = np.array(image)

    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)

    _, mask = cv2.threshold(
        gray,
        30,
        255,
        cv2.THRESH_BINARY
    )

    result = cv2.bitwise_and(
        image_np,
        image_np,
        mask=mask
    )

    return Image.fromarray(result)


def apply_optional_preprocessing(image, method="none", segmenter=None):
    method = str(method).strip().lower()
    if method == "none":
        return image.convert("RGB")
    if method == "crop":
        return crop_image(image)
    if method == "clahe":
        return apply_clahe(image)
    if method == "segmentation":
        return apply_segmentation(image)
    raise ValueError(f"Unknown preprocessing method {method!r}")

def save_processed_image(image, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=95)
    return str(output_path)
