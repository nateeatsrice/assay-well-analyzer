"""
Database initialization and helper utilities.

Provides SQLAlchemy engine/session management and convenience functions for
inserting well results and querying sensor data.

Usage
-----
    python src/db/init_db.py          # Run init.sql against the database
"""

import os
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://assay:assay@localhost:5432/assay_db")

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)


def init_database():
    """Execute the init.sql schema script."""
    sql_path = Path(__file__).parent / "init.sql"
    sql = sql_path.read_text()

    with engine.begin() as conn:
        # Split on semicolons and execute each statement
        for statement in sql.split(";"):
            stmt = statement.strip()
            if stmt and not stmt.startswith("--"):
                try:
                    conn.execute(text(stmt))
                except Exception as e:
                    print(f"Warning: {e}")

    print("Database initialized successfully.")


def insert_well_results(plate_id: str, results: list[dict]):
    """Insert a batch of well analysis results."""
    with engine.begin() as conn:
        # Ensure plate exists
        conn.execute(
            text("INSERT INTO plates (plate_id) VALUES (:pid) ON CONFLICT DO NOTHING"),
            {"pid": plate_id},
        )

        for r in results:
            conn.execute(
                text("""
                    INSERT INTO well_results
                        (plate_id, well_id, well_index, center_x, center_y, radius,
                         mean_intensity, std_intensity, max_intensity, min_intensity,
                         area, circularity, snr, predicted_label, confidence)
                    VALUES
                        (:plate_id, :well_id, :well_index, :center_x, :center_y, :radius,
                         :mean_intensity, :std_intensity, :max_intensity, :min_intensity,
                         :area, :circularity, :snr, :predicted_label, :confidence)
                """),
                {
                    "plate_id": plate_id,
                    "well_id": r.get("well_id", ""),
                    "well_index": r.get("well_index", 0),
                    "center_x": r.get("center_x", 0),
                    "center_y": r.get("center_y", 0),
                    "radius": r.get("radius", 0),
                    "mean_intensity": r.get("mean_intensity", 0),
                    "std_intensity": r.get("std_intensity", 0),
                    "max_intensity": r.get("max_intensity", 0),
                    "min_intensity": r.get("min_intensity", 0),
                    "area": r.get("area", 0),
                    "circularity": r.get("circularity", 0),
                    "snr": r.get("snr", 0),
                    "predicted_label": r.get("predicted_label", "unknown"),
                    "confidence": r.get("confidence", 0.0),
                },
            )


def get_recent_sensor_data(instrument_id: str, hours: int = 24) -> list[dict]:
    """Query recent sensor readings for an instrument."""
    with engine.connect() as conn:
        result = conn.execute(
            text("""
                SELECT * FROM sensor_readings
                WHERE instrument_id = :inst
                  AND timestamp > NOW() - INTERVAL ':hours hours'
                ORDER BY timestamp DESC
                LIMIT 500
            """),
            {"inst": instrument_id, "hours": hours},
        )
        return [dict(row._mapping) for row in result]


if __name__ == "__main__":
    init_database()
