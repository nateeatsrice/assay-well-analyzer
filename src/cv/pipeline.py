"""
OpenCV pipeline for assay plate image processing.

Segments individual wells from plate images, extracts features (mean intensity,
area, circularity, std deviation), and prepares data for downstream ML classification.

Usage
-----
    python src/cv/pipeline.py --input_dir data/raw --output_dir data/processed
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def segment_wells(image: np.ndarray, min_radius: int = 15, max_radius: int = 35) -> list[dict]:
    """Detect circular wells in a grayscale plate image using HoughCircles."""
    blurred = cv2.GaussianBlur(image, (9, 9), 2)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=40,
        param1=50,
        param2=25,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    if circles is None:
        return []

    circles = np.round(circles[0]).astype(int)
    wells = [{"center_x": int(cx), "center_y": int(cy), "radius": int(r)} for cx, cy, r in circles]
    wells.sort(key=lambda w: (w["center_y"] // 40, w["center_x"]))

    return wells


def extract_well_features(image: np.ndarray, well: dict) -> dict:
    """Extract quantitative features from a single well ROI."""
    cx, cy, r = well["center_x"], well["center_y"], well["radius"]
    h, w = image.shape[:2]

    # Circular mask for the well
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), r, 255, -1)
    pixels = image[mask == 255].astype(np.float64)

    if len(pixels) == 0:
        return {k: 0.0 for k in ["mean_intensity", "std_intensity", "max_intensity", "min_intensity", "area", "circularity", "snr"]}

    mean_val = np.mean(pixels)
    std_val = np.std(pixels)

    # Signal-to-noise: compare well signal to surrounding background ring
    bg_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(bg_mask, (cx, cy), r + 10, 255, -1)
    cv2.circle(bg_mask, (cx, cy), r + 3, 0, -1)
    bg_pixels = image[bg_mask == 255].astype(np.float64)
    bg_mean = np.mean(bg_pixels) if len(bg_pixels) > 0 else 1.0
    bg_std = np.std(bg_pixels) if len(bg_pixels) > 0 else 1.0
    snr = (mean_val - bg_mean) / bg_std if bg_std > 0 else 0.0

    # Contour-based circularity
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        circularity = (4 * np.pi * area) / (perimeter**2) if perimeter > 0 else 0.0
    else:
        area, circularity = 0.0, 0.0

    return {
        "mean_intensity": round(float(mean_val), 4),
        "std_intensity": round(float(std_val), 4),
        "max_intensity": float(np.max(pixels)),
        "min_intensity": float(np.min(pixels)),
        "area": float(area),
        "circularity": round(float(circularity), 4),
        "snr": round(float(snr), 4),
    }


def process_plate(image_path: Path, metadata_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Run the full CV pipeline on a single plate image."""
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    plate_id = image_path.stem
    wells = segment_wells(image)

    records = []
    for i, well in enumerate(wells):
        features = extract_well_features(image, well)
        record = {"plate_id": plate_id, "well_index": i, **{k: well[k] for k in ["center_x", "center_y", "radius"]}, **features}

        if metadata_df is not None:
            plate_meta = metadata_df[metadata_df["plate_id"] == plate_id]
            if not plate_meta.empty:
                distances = np.sqrt(
                    (plate_meta["center_x"] - well["center_x"]) ** 2
                    + (plate_meta["center_y"] - well["center_y"]) ** 2
                )
                nearest_idx = distances.idxmin()
                record["label"] = plate_meta.loc[nearest_idx, "label"]
                record["well_id"] = plate_meta.loc[nearest_idx, "well_id"]

        records.append(record)

    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description="Process plate images through the CV pipeline.")
    parser.add_argument("--input_dir", type=str, default="data/raw")
    parser.add_argument("--output_dir", type=str, default="data/processed")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = input_dir / "plate_metadata.csv"
    metadata_df = pd.read_csv(metadata_path) if metadata_path.exists() else None

    plate_images = sorted(input_dir.glob("PLT-*.png"))
    if not plate_images:
        print(f"No plate images found in {input_dir}")
        return

    all_features = []
    for img_path in plate_images:
        df = process_plate(img_path, metadata_df)
        all_features.append(df)
        print(f"Processed {img_path.name}: {len(df)} wells detected")

    combined = pd.concat(all_features, ignore_index=True)
    features_path = output_dir / "well_features.csv"
    combined.to_csv(features_path, index=False)
    print(f"\nDone. {len(combined)} wells from {len(plate_images)} plates -> {features_path}")


if __name__ == "__main__":
    main()
