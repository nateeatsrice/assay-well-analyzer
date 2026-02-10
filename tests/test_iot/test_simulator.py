"""Tests for the MQTT IoT sensor simulator."""

import numpy as np
import pytest

from src.iot.simulator import generate_reading


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def test_reading_has_required_fields(rng):
    reading = generate_reading(rng, step=0)
    required = {"instrument_id", "timestamp", "reading_id", "temperature_c", "humidity_pct", "status", "plates_processed", "error_code"}
    assert set(reading.keys()) == required


def test_temperature_in_reasonable_range(rng):
    """Temperature should stay within ±5C of nominal range."""
    for step in range(100):
        reading = generate_reading(rng, step)
        assert 15.0 <= reading["temperature_c"] <= 30.0


def test_humidity_in_reasonable_range(rng):
    for step in range(100):
        reading = generate_reading(rng, step)
        assert 20.0 <= reading["humidity_pct"] <= 80.0


def test_error_code_only_on_error_status(rng):
    """error_code should be None unless status is 'error'."""
    for step in range(200):
        reading = generate_reading(rng, step)
        if reading["status"] != "error":
            assert reading["error_code"] is None
        else:
            assert reading["error_code"] is not None
            assert reading["error_code"].startswith("E-")
