"""Run the linear algebra image processing demonstration."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from image_processing import (
    adjust_brightness,
    create_sample_image,
    load_rgb_image,
    reflect_horizontal,
    rgb_to_grayscale,
    rotate_90_ccw,
    rotation_matrix_demo,
    save_rgb_image,
    split_rgb_channels,
    transpose_image,
)


def create_comparison_figure(images: dict[str, np.ndarray], destination: Path) -> None:
    """Write a labeled comparison mosaic of the original and transformations."""
    columns = 3
    rows = math.ceil(len(images) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(12, 4 * rows), constrained_layout=True)
    for axis, (title, image) in zip(np.atleast_1d(axes).flat, images.items()):
        axis.imshow(image, cmap="gray" if image.ndim == 2 else None, vmin=0, vmax=255)
        axis.set_title(title)
        axis.axis("off")
    for axis in np.atleast_1d(axes).flat[len(images) :]:
        axis.axis("off")
    figure.suptitle("Image Processing Through Matrix Operations", fontsize=16)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)


def process_image(image: np.ndarray, output_dir: Path, brightness: float = 35) -> dict[str, np.ndarray]:
    """Save all required outputs and return transformed image arrays."""
    red, green, blue = split_rgb_channels(image)
    gray = rgb_to_grayscale(image)
    results = {
        "Original": image,
        "Grayscale": gray,
        "Red channel": red,
        "Green channel": green,
        "Blue channel": blue,
        "Transpose": transpose_image(image),
        "Horizontal reflection": reflect_horizontal(image),
        "90° counterclockwise rotation": rotate_90_ccw(image),
        f"Brightness +{brightness:g}": adjust_brightness(image, brightness),
    }
    for name, array in results.items():
        if name == "Original":
            continue
        slug = name.lower().replace("°", "deg").replace("+", "plus").replace(" ", "_").replace("-", "_")
        if array.ndim == 2:
            from PIL import Image

            destination = output_dir / f"{slug}.png"
            destination.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(array, mode="L").save(destination)
        else:
            save_rgb_image(array, output_dir / f"{slug}.png")
    create_comparison_figure(results, output_dir / "comparison.png")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="RGB image path; omit to generate a sample image")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="directory for transformed images")
    parser.add_argument("--brightness", type=float, default=35, help="brightness offset (default: 35)")
    args = parser.parse_args()
    try:
        if args.input:
            image = load_rgb_image(args.input)
            input_path = args.input
        else:
            image = create_sample_image()
            input_path = args.output_dir / "sample_input.png"
            save_rgb_image(image, input_path)
        _, _, product = rotation_matrix_demo()
        process_image(image, args.output_dir, args.brightness)
    except (FileNotFoundError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(f"Loaded {input_path} as RGB matrix with shape {image.shape} and dtype {image.dtype}.")
    print("Rotation demonstration: [[0, -1], [1, 0]] @ [2, 3] =", product.tolist())
    print(f"Saved transformed images and comparison figure in {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
