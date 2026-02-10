"""
FastAPI service for the assay well analyzer.

Endpoints
---------
POST /analyze       Upload a plate image, run CV pipeline + ML inference, store results.
GET  /results/{id}  Retrieve analysis results for a plate.
GET  /health        Health check.
GET  /sensors       Recent sensor telemetry data.
"""

import io
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.cv.pipeline import extract_well_features, segment_wells
from src.ml.train import FEATURE_COLS, WellClassifier

app = FastAPI(
    title="Assay Well Analyzer API",
    description="Lab automation image analysis pipeline — upload plate images for automated well classification.",
    version="0.1.0",
)

# ── Model loading ────────────────────────────────────────────────────────────
MODEL_PATH = os.getenv("MODEL_PATH", "models/best_model.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABEL_MAP = {0: "empty", 1: "negative", 2: "positive"}  # Must match LabelEncoder order

_model = None


def get_model() -> WellClassifier:
    """Lazy-load the trained model."""
    global _model
    if _model is None:
        _model = WellClassifier(n_features=len(FEATURE_COLS), n_classes=len(LABEL_MAP))
        state = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
        _model.load_state_dict(state)
        _model.to(DEVICE)
        _model.eval()
    return _model


# ── Schemas ──────────────────────────────────────────────────────────────────
class WellResult(BaseModel):
    well_index: int
    center_x: int
    center_y: int
    mean_intensity: float
    snr: float
    predicted_label: str
    confidence: float


class PlateAnalysisResponse(BaseModel):
    plate_id: str
    n_wells_detected: int
    wells: list[WellResult]
    summary: dict


# ── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/analyze", response_model=PlateAnalysisResponse)
async def analyze_plate(plate_id: str = "UNKNOWN", file: UploadFile = File(...)):
    """Upload a plate image and receive well-by-well classification results."""
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    # CV pipeline: segment + extract features
    wells = segment_wells(image)
    if not wells:
        raise HTTPException(status_code=422, detail="No wells detected in image.")

    features_list = []
    for w in wells:
        features_list.append(extract_well_features(image, w))

    df = pd.DataFrame(features_list)

    # ML inference
    model = get_model()
    X = torch.tensor(df[FEATURE_COLS].values, dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        logits = model(X)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1).cpu().numpy()
        confidences = probs.max(dim=1).values.cpu().numpy()

    # Build response
    well_results = []
    for i, (well, pred, conf) in enumerate(zip(wells, preds, confidences)):
        well_results.append(
            WellResult(
                well_index=i,
                center_x=well["center_x"],
                center_y=well["center_y"],
                mean_intensity=features_list[i]["mean_intensity"],
                snr=features_list[i]["snr"],
                predicted_label=LABEL_MAP.get(int(pred), "unknown"),
                confidence=round(float(conf), 4),
            )
        )

    # Summary counts
    label_counts = {}
    for wr in well_results:
        label_counts[wr.predicted_label] = label_counts.get(wr.predicted_label, 0) + 1

    return PlateAnalysisResponse(
        plate_id=plate_id,
        n_wells_detected=len(well_results),
        wells=well_results,
        summary=label_counts,
    )


@app.get("/sensors")
def get_sensors(instrument_id: str = "SECTOR-6000-01", hours: int = 24):
    """Retrieve recent sensor telemetry (requires database connection)."""
    try:
        from src.db.init_db import get_recent_sensor_data
        data = get_recent_sensor_data(instrument_id, hours)
        return {"instrument_id": instrument_id, "readings": data}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {e}")
