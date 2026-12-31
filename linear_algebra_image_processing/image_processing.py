"""Matrix-based image operations for an introductory linear algebra project."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


def validate_rgb_array(image: np.ndarray) -> np.ndarray:
    """Return an RGB uint8 array after validating shape, type, and pixel range."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3 or not array.shape[0] or not array.shape[1]:
        raise ValueError("Image must have non-empty height x width x 3 RGB dimensions.")
    if (
        not np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.bool_)
        or np.issubdtype(array.dtype, np.complexfloating)
    ):
        raise TypeError("Image pixels must be numeric values.")
    if not np.isfinite(array).all():
        raise ValueError("Image pixels must be finite.")
    if np.any(array < 0) or np.any(array > 255):
        raise ValueError("Image pixel values must be within 0..255.")
    return np.rint(array).astype(np.uint8)


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Load a supported image file and convert it to an RGB uint8 matrix array."""
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    try:
        with Image.open(image_path) as image:
            return validate_rgb_array(np.asarray(image.convert("RGB")))
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Unsupported or unreadable image file: {image_path}") from exc


def split_rgb_channels(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return red, green, and blue 2D channel matrices."""
    rgb = validate_rgb_array(image)
    return tuple(rgb[:, :, index].copy() for index in range(3))  # type: ignore[return-value]


def rgb_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Apply the weighted linear map Y = .299R + .587G + .114B."""
    rgb = validate_rgb_array(image).astype(np.float64)
    gray = rgb @ np.array([0.299, 0.587, 0.114])
    return np.rint(np.clip(gray, 0, 255)).astype(np.uint8)


def transpose_image(image: np.ndarray) -> np.ndarray:
    """Transpose the row/column axes of the image matrix (swap x and y)."""
    rgb = validate_rgb_array(image)
    return np.transpose(rgb, (1, 0, 2)).copy()


def reflect_horizontal(image: np.ndarray) -> np.ndarray:
    """Reflect an image horizontally across its vertical centerline."""
    return np.flip(validate_rgb_array(image), axis=1).copy()


def rotate_90_ccw(image: np.ndarray) -> np.ndarray:
    """Rotate image 90 degrees counterclockwise in screen coordinates."""
    return np.rot90(validate_rgb_array(image), k=1, axes=(0, 1)).copy()


def adjust_brightness(image: np.ndarray, offset: int | float) -> np.ndarray:
    """Add a constant to every RGB channel, clipping results to byte range."""
    if (
        isinstance(offset, (bool, np.bool_))
        or not np.isscalar(offset)
        or not np.isrealobj(offset)
        or not np.isfinite(offset)
    ):
        raise ValueError("Brightness offset must be a finite number.")
    shifted = validate_rgb_array(image).astype(np.float64) + float(offset)
    return np.rint(np.clip(shifted, 0, 255)).astype(np.uint8)


def rotation_matrix_demo() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the requested matrix, input vector, and product R p = (-3, 2)."""
    matrix = np.array([[0, -1], [1, 0]], dtype=int)
    point = np.array([2, 3], dtype=int)
    return matrix, point, matrix @ point


def save_rgb_image(image: np.ndarray, path: str | Path) -> Path:
    """Save an RGB image after creating parent directories."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(validate_rgb_array(image), mode="RGB").save(destination)
    return destination


def create_sample_image(width: int = 160, height: int = 120) -> np.ndarray:
    """Create a deterministic synthetic RGB image for a reproducible demo."""
    if (
        isinstance(width, (bool, np.bool_))
        or isinstance(height, (bool, np.bool_))
        or not isinstance(width, (int, np.integer))
        or not isinstance(height, (int, np.integer))
        or width < 2
        or height < 2
    ):
        raise ValueError("Sample image width and height must be integers of at least 2.")
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    xx, yy = np.meshgrid(x, y)
    red = xx
    green = yy
    blue = ((xx.astype(np.uint16) + yy.astype(np.uint16)) // 2).astype(np.uint8)
    image = np.stack((red, green, blue), axis=2)
    image[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = (245, 190, 55)
    image[height // 3 : 2 * height // 3, width // 3 : 2 * width // 3] = (45, 100, 210)
    return image
