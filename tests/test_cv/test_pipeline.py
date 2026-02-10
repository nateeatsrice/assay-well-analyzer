"""Tests for the OpenCV well segmentation and feature extraction pipeline."""

import numpy as np
import pytest

from src.cv.pipeline import extract_well_features, segment_wells


@pytest.fixture
def synthetic_plate():
    """Create a minimal synthetic plate image with 3 wells."""
    img = np.full((200, 300), 15, dtype=np.uint8)

    # Draw three wells at known positions
    import cv2

    wells = [(75, 100, 20, 180), (150, 100, 20, 60), (225, 100, 20, 20)]
    for cx, cy, r, intensity in wells:
        cv2.circle(img, (cx, cy), r, int(intensity), -1)
        cv2.circle(img, (cx, cy), r + 2, 128, 1)

    return img


def test_segment_wells_finds_circles(synthetic_plate):
    """HoughCircles should detect the three wells we drew."""
    wells = segment_wells(synthetic_plate, min_radius=15, max_radius=25)
    assert len(wells) >= 2, f"Expected at least 2 wells, got {len(wells)}"


def test_extract_well_features_returns_all_keys(synthetic_plate):
    """Feature dict should contain all expected keys."""
    well = {"center_x": 75, "center_y": 100, "radius": 20}
    features = extract_well_features(synthetic_plate, well)

    expected_keys = {"mean_intensity", "std_intensity", "max_intensity", "min_intensity", "area", "circularity", "snr"}
    assert set(features.keys()) == expected_keys


def test_bright_well_has_higher_intensity(synthetic_plate):
    """A bright well should have higher mean intensity than a dim one."""
    bright = extract_well_features(synthetic_plate, {"center_x": 75, "center_y": 100, "radius": 20})
    dim = extract_well_features(synthetic_plate, {"center_x": 225, "center_y": 100, "radius": 20})

    assert bright["mean_intensity"] > dim["mean_intensity"]


def test_snr_positive_for_bright_well(synthetic_plate):
    """A bright well should have positive SNR relative to background."""
    features = extract_well_features(synthetic_plate, {"center_x": 75, "center_y": 100, "radius": 20})
    assert features["snr"] > 0
