"""
Image preprocessing utilities for chest X-rays.

Chest X-rays often need specific preprocessing:
- DICOM → PIL conversion
- Histogram equalization for contrast enhancement
- Normalization for model inputs
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps


def load_xray(path: str | Path) -> Image.Image:
    """
    Load a chest X-ray from a file path.
    Supports JPEG, PNG, and DICOM (.dcm) formats.

    Returns a PIL Image in RGB mode.
    """
    path = Path(path)

    if path.suffix.lower() == ".dcm":
        return _load_dicom(path)

    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _load_dicom(path: Path) -> Image.Image:
    """Load a DICOM file using pydicom."""
    try:
        import pydicom
    except ImportError:
        raise ImportError("Install pydicom: pip install pydicom")

    dcm = pydicom.dcmread(str(path))
    pixel_array = dcm.pixel_array.astype(float)

    # Normalize to 0-255
    pixel_array = (pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min() + 1e-8)
    pixel_array = (pixel_array * 255).astype(np.uint8)

    img = Image.fromarray(pixel_array)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def preprocess_xray(
    image: Image.Image,
    target_size: tuple[int, int] = (512, 512),
    enhance_contrast: bool = True,
    normalize: bool = False,
) -> Image.Image:
    """
    Standard preprocessing pipeline for chest X-rays.

    Steps:
    1. Convert to grayscale then back to RGB (standardise channels)
    2. Resize to target_size
    3. Optional histogram equalization for contrast
    4. Optional pixel normalization

    Parameters
    ----------
    image          : PIL Image
    target_size    : (width, height) to resize to
    enhance_contrast : apply histogram equalization
    normalize      : normalize pixel values to [0, 1] (returns float array if True)

    Returns
    -------
    PIL Image (or numpy array if normalize=True)
    """
    # Standardise to grayscale then RGB
    img = image.convert("L").convert("RGB")

    # Resize
    img = img.resize(target_size, Image.LANCZOS)

    # Contrast enhancement via histogram equalization
    if enhance_contrast:
        gray = img.convert("L")
        equalized = ImageOps.equalize(gray)
        img = equalized.convert("RGB")

    if normalize:
        arr = np.array(img).astype(np.float32) / 255.0
        return arr

    return img


def resize_preserve_aspect(
    image: Image.Image,
    max_side: int = 512,
) -> Image.Image:
    """Resize image so the longer side equals max_side, preserving aspect ratio."""
    w, h = image.size
    if max(w, h) <= max_side:
        return image
    scale = max_side / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    return image.resize((new_w, new_h), Image.LANCZOS)
