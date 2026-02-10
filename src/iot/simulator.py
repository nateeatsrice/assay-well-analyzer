"""
IoT sensor simulator that publishes instrument telemetry over MQTT.

Simulates the kind of environmental and status data a lab instrument would
emit: temperature, humidity, plate reader status, and error codes.  Data is
published to topic ``lab/instruments/<instrument_id>/telemetry``.

Usage
-----
    python src/iot/simulator.py --broker localhost --port 1883 --interval 2.0
"""

import argparse
import json
import time
import uuid
from datetime import datetime, timezone

import numpy as np

try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None


INSTRUMENT_ID = "SECTOR-6000-01"

# Normal operating ranges
TEMP_RANGE = (22.0, 25.0)      # Celsius
HUMIDITY_RANGE = (35.0, 55.0)  # Percent RH
STATUSES = ["idle", "reading", "calibrating", "processing", "error"]
STATUS_WEIGHTS = [0.30, 0.40, 0.10, 0.15, 0.05]


def generate_reading(rng: np.random.Generator, step: int) -> dict:
    """Produce a single telemetry reading."""
    # Simulate slow temperature drift with sinusoidal component
    base_temp = np.mean(TEMP_RANGE)
    temp = base_temp + 1.0 * np.sin(step / 50) + rng.normal(0, 0.3)
    temp = float(np.clip(temp, TEMP_RANGE[0] - 2, TEMP_RANGE[1] + 2))

    humidity = rng.uniform(*HUMIDITY_RANGE) + rng.normal(0, 1.5)
    humidity = float(np.clip(humidity, 20.0, 80.0))

    status = rng.choice(STATUSES, p=STATUS_WEIGHTS)

    reading = {
        "instrument_id": INSTRUMENT_ID,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "reading_id": uuid.uuid4().hex[:12],
        "temperature_c": round(temp, 2),
        "humidity_pct": round(humidity, 2),
        "status": status,
        "plates_processed": int(rng.integers(0, 200)),
        "error_code": "E-" + str(rng.integers(100, 999)) if status == "error" else None,
    }

    return reading


def run_simulator(broker: str, port: int, interval: float, max_readings: int | None = None):
    """Connect to MQTT broker and publish readings at the given interval."""
    if mqtt is None:
        raise ImportError("paho-mqtt is required.  Install with: pip install paho-mqtt")

    client = mqtt.Client(client_id=f"sim-{INSTRUMENT_ID}", protocol=mqtt.MQTTv5)
    client.connect(broker, port, keepalive=60)
    client.loop_start()

    topic = f"lab/instruments/{INSTRUMENT_ID}/telemetry"
    rng = np.random.default_rng(42)

    print(f"Publishing to {broker}:{port} on topic '{topic}' every {interval}s")
    print("Press Ctrl+C to stop.\n")

    step = 0
    try:
        while max_readings is None or step < max_readings:
            reading = generate_reading(rng, step)
            payload = json.dumps(reading)
            client.publish(topic, payload, qos=1)

            status_icon = "!" if reading["status"] == "error" else "."
            print(f"  [{step:04d}] {status_icon} temp={reading['temperature_c']}C  "
                  f"humidity={reading['humidity_pct']}%  status={reading['status']}")

            step += 1
            time.sleep(interval)
    except KeyboardInterrupt:
        print(f"\nStopped after {step} readings.")
    finally:
        client.loop_stop()
        client.disconnect()


def main():
    parser = argparse.ArgumentParser(description="Simulate lab instrument IoT telemetry over MQTT.")
    parser.add_argument("--broker", type=str, default="localhost", help="MQTT broker address")
    parser.add_argument("--port", type=int, default=1883, help="MQTT broker port")
    parser.add_argument("--interval", type=float, default=2.0, help="Seconds between readings")
    parser.add_argument("--max_readings", type=int, default=None, help="Stop after N readings (None = infinite)")
    args = parser.parse_args()

    run_simulator(args.broker, args.port, args.interval, args.max_readings)


if __name__ == "__main__":
    main()
