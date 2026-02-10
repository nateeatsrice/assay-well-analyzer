"""
Generate synthetic multi-well assay plate images for the computer vision pipeline.

Simulates the output of an MSD SECTOR-style plate reader by creating 96-well plate
images with varying signal intensities across wells.  Each plate is saved as a PNG
with an accompanying metadata CSV that records the ground-truth labels (positive,
negative, empty) and intensity values for each well.

Usage
-----
    python data/generate_plate_images.py --n_plates 50 --output_dir data/raw
"""

import argparse
import csv
import uuid
from pathlib import Path

import cv2
import numpy as np

# ── Well parameters ──────────────────────────────────────────────────────────
PLATE_ROWS = 8
PLATE_COLS = 12
WELL_RADIUS = 22
WELL_SPACING = 58
MARGIN_X = 50
MARGIN_Y = 50
IMG_WIDTH = MARGIN_X * 2 + WELL_SPACING * (PLATE_COLS - 1)
IMG_HEIGHT = MARGIN_Y * 2 + WELL_SPACING * (PLATE_ROWS - 1)

CLASS_PROBS = {"positive": 0.35, "negative": 0.45, "empty": 0.20}


def _draw_well(img: np.ndarray, cx: int, cy: int, label: str, rng: np.random.Generator) -> float:
    """Draw a single well onto the plate image and return its intensity value."""
    if label == "positive":
        intensity = rng.integers(160, 240)
        noise_std = 15
    elif label == "negative":
        intensity = rng.integers(40, 90)
        noise_std = 10
    else:
        intensity = rng.integers(10, 30)
        noise_std = 5

    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.circle(mask, (cx, cy), WELL_RADIUS, 255, -1)

    well_patch = np.full(img.shape[:2], intensity, dtype=np.float32)
    noise = rng.normal(0, noise_std, img.shape[:2]).astype(np.float32)
    well_patch = np.clip(well_patch + noise, 0, 255).astype(np.uint8)

    img[mask == 255] = well_patch[mask == 255]
    cv2.circle(img, (cx, cy), WELL_RADIUS + 2, 128, 1)

    return float(intensity)


def generate_plate(plate_id: str, rng: np.random.Generator) -> tuple[np.ndarray, list[dict]]:
    """Generate a single 96-well plate image with metadata."""
    img = np.full((IMG_HEIGHT, IMG_WIDTH), 15, dtype=np.uint8)

    bg_noise = rng.normal(0, 3, img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + bg_noise, 0, 255).astype(np.uint8)

    metadata = []
    labels = list(CLASS_PROBS.keys())
    probs = list(CLASS_PROBS.values())

    for row in range(PLATE_ROWS):
        for col in range(PLATE_COLS):
            cx = MARGIN_X + col * WELL_SPACING
            cy = MARGIN_Y + row * WELL_SPACING

            label = rng.choice(labels, p=probs)
            intensity = _draw_well(img, cx, cy, label, rng)

            well_id = f"{chr(65 + row)}{col + 1:02d}"
            metadata.append({
                "plate_id": plate_id,
                "well_id": well_id,
                "row": row,
                "col": col,
                "center_x": cx,
                "center_y": cy,
                "label": label,
                "intensity": round(intensity, 2),
            })

    return img, metadata


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic assay plate images.")
    parser.add_argument("--n_plates", type=int, default=50, help="Number of plates to generate")
    parser.add_argument("--output_dir", type=str, default="data/raw", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    all_metadata = []

    for i in range(args.n_plates):
        plate_id = f"PLT-{uuid.uuid4().hex[:8].upper()}"
        img, metadata = generate_plate(plate_id, rng)

        img_path = output_dir / f"{plate_id}.png"
        cv2.imwrite(str(img_path), img)
        all_metadata.extend(metadata)

        if (i + 1) % 10 == 0:
            print(f"Generated {i + 1}/{args.n_plates} plates")

    csv_path = output_dir / "plate_metadata.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_metadata[0].keys())
        writer.writeheader()
        writer.writerows(all_metadata)

    print(f"\nDone. {args.n_plates} plates saved to {output_dir}/")
    print(f"Metadata written to {csv_path} ({len(all_metadata)} wells)")


if __name__ == "__main__":
    main()
