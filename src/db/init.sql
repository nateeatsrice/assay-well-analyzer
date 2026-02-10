-- Initialize the assay_db schema with TimescaleDB hypertables.
-- This script runs automatically on first docker compose up via the
-- docker-entrypoint-initdb.d mount.

-- Enable TimescaleDB
CREATE EXTENSION IF NOT EXISTS timescaledb;

-- ── Assay metadata (relational) ─────────────────────────────────────────────

CREATE TABLE IF NOT EXISTS plates (
    plate_id        TEXT PRIMARY KEY,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    operator        TEXT,
    experiment_id   TEXT,
    notes           TEXT
);

CREATE TABLE IF NOT EXISTS well_results (
    id              SERIAL PRIMARY KEY,
    plate_id        TEXT NOT NULL REFERENCES plates(plate_id),
    well_id         TEXT NOT NULL,          -- e.g. "A01"
    well_index      INT,
    center_x        INT,
    center_y        INT,
    radius          INT,
    mean_intensity  FLOAT,
    std_intensity   FLOAT,
    max_intensity   FLOAT,
    min_intensity   FLOAT,
    area            FLOAT,
    circularity     FLOAT,
    snr             FLOAT,
    predicted_label TEXT,                   -- model output: positive/negative/empty
    confidence      FLOAT,
    processed_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_well_results_plate ON well_results(plate_id);
CREATE INDEX idx_well_results_label ON well_results(predicted_label);

-- ── Sensor telemetry (time-series) ──────────────────────────────────────────

CREATE TABLE IF NOT EXISTS sensor_readings (
    timestamp           TIMESTAMPTZ NOT NULL,
    instrument_id       TEXT NOT NULL,
    temperature_c       FLOAT,
    humidity_pct        FLOAT,
    status              TEXT,
    plates_processed    INT,
    error_code          TEXT
);

-- Convert to TimescaleDB hypertable for efficient time-series queries
SELECT create_hypertable('sensor_readings', 'timestamp', if_not_exists => TRUE);

CREATE INDEX idx_sensor_instrument ON sensor_readings(instrument_id, timestamp DESC);

-- ── Useful views ────────────────────────────────────────────────────────────

CREATE OR REPLACE VIEW sensor_hourly_avg AS
SELECT
    time_bucket('1 hour', timestamp) AS hour,
    instrument_id,
    AVG(temperature_c)  AS avg_temp,
    AVG(humidity_pct)   AS avg_humidity,
    COUNT(*)            AS n_readings,
    COUNT(*) FILTER (WHERE status = 'error') AS n_errors
FROM sensor_readings
GROUP BY hour, instrument_id
ORDER BY hour DESC;
