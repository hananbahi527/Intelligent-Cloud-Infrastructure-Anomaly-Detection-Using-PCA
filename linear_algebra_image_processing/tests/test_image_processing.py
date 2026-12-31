import numpy as np
import pytest
from PIL import Image

from image_processing import (
    adjust_brightness,
    load_rgb_image,
    reflect_horizontal,
    rgb_to_grayscale,
    rotate_90_ccw,
    rotation_matrix_demo,
    save_rgb_image,
    split_rgb_channels,
    transpose_image,
)


def sample():
    return np.array(
        [[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [10, 20, 30]]],
        dtype=np.uint8,
    )


def test_rgb_to_grayscale_exact_known_values():
    expected = np.array([[76, 150], [29, 18]], dtype=np.uint8)
    np.testing.assert_array_equal(rgb_to_grayscale(sample()), expected)


def test_transpose_swaps_matrix_axes_and_preserves_channels():
    expected = np.transpose(sample(), (1, 0, 2))
    np.testing.assert_array_equal(transpose_image(sample()), expected)


def test_channel_split_is_exact_and_returns_independent_matrices():
    red, green, blue = split_rgb_channels(sample())
    np.testing.assert_array_equal(red, [[255, 0], [0, 10]])
    np.testing.assert_array_equal(green, [[0, 255], [0, 20]])
    np.testing.assert_array_equal(blue, [[0, 0], [255, 30]])
    red[0, 0] = 0
    assert sample()[0, 0, 0] == 255


def test_horizontal_reflection_reverses_columns():
    np.testing.assert_array_equal(reflect_horizontal(sample()), sample()[:, ::-1])


def test_90_degree_counterclockwise_rotation():
    np.testing.assert_array_equal(rotate_90_ccw(sample()), np.rot90(sample(), 1))


def test_brightness_addition_and_clipping():
    result = adjust_brightness(sample(), 30)
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result[0, 0], [255, 30, 30])
    np.testing.assert_array_equal(result[1, 1], [40, 50, 60])
    np.testing.assert_array_equal(adjust_brightness(sample(), -30)[1, 1], [0, 0, 0])


def test_rotation_matrix_multiplication():
    matrix, point, product = rotation_matrix_demo()
    np.testing.assert_array_equal(matrix @ point, [-3, 2])
    np.testing.assert_array_equal(product, [-3, 2])


def test_missing_and_invalid_image_files_raise_clear_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_rgb_image(tmp_path / "missing.png")
    invalid = tmp_path / "invalid.png"
    invalid.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported or unreadable"):
        load_rgb_image(invalid)


def test_load_and_save_rgb_image_round_trip(tmp_path):
    source = tmp_path / "source.png"
    destination = tmp_path / "nested" / "result.png"
    Image.fromarray(sample(), mode="RGB").save(source)
    loaded = load_rgb_image(source)
    np.testing.assert_array_equal(loaded, sample())
    assert save_rgb_image(loaded, destination) == destination
    with Image.open(destination) as saved:
        saved.verify()
    np.testing.assert_array_equal(load_rgb_image(destination), sample())


def test_invalid_dimensions_and_pixel_range_are_rejected():
    with pytest.raises(ValueError, match="dimensions"):
        transpose_image(np.zeros((3, 3), dtype=np.uint8))
    invalid = sample().astype(np.int16)
    invalid[0, 0, 0] = 300
    with pytest.raises(ValueError, match="0..255"):
        rgb_to_grayscale(invalid)


def test_complex_pixels_and_brightness_offsets_are_rejected():
    complex_pixels = sample().astype(np.complex128)
    complex_pixels[0, 0, 0] += 1j
    with pytest.raises(TypeError, match="numeric"):
        rgb_to_grayscale(complex_pixels)

    for offset in (True, float("nan"), float("inf"), complex(2, 1)):
        with pytest.raises(ValueError, match="finite number"):
            adjust_brightness(sample(), offset)


def test_sample_dimensions_must_be_integers():
    from image_processing import create_sample_image

    for dimensions in ((1, 10), (10, 1), (2.5, 10), (10, 2.5), (True, 10)):
        with pytest.raises(ValueError, match="integers of at least 2"):
            create_sample_image(*dimensions)
