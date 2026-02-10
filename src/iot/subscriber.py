"""
MQTT subscriber that listens for instrument telemetry and writes to the database.

Runs as a background service (or standalone) and inserts each incoming reading
into the ``sensor_readings`` TimescaleDB hypertable.

Usage
-----
    python src/iot/subscriber.py --broker localhost --port 1883
"""

import argparse
import json
import os

try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None

from sqlalchemy import create_engine, text

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://assay:assay@localhost:5432/assay_db")
TOPIC_PATTERN = "lab/instruments/+/telemetry"


def _get_engine():
    return create_engine(DATABASE_URL)


def on_message(client, userdata, msg):
    """Callback: parse MQTT payload and insert into sensor_readings table."""
    try:
        data = json.loads(msg.payload.decode())
        engine = userdata["engine"]

        with engine.begin() as conn:
            conn.execute(
                text("""
                    INSERT INTO sensor_readings (timestamp, instrument_id, temperature_c, humidity_pct, status, plates_processed, error_code)
                    VALUES (:ts, :inst, :temp, :hum, :status, :plates, :err)
                """),
                {
                    "ts": data["timestamp"],
                    "inst": data["instrument_id"],
                    "temp": data["temperature_c"],
                    "hum": data["humidity_pct"],
                    "status": data["status"],
                    "plates": data["plates_processed"],
                    "err": data.get("error_code"),
                },
            )
        print(f"  Ingested reading from {data['instrument_id']}")

    except Exception as e:
        print(f"  Error processing message: {e}")


def run_subscriber(broker: str, port: int):
    """Connect to MQTT and listen for telemetry indefinitely."""
    if mqtt is None:
        raise ImportError("paho-mqtt is required.")

    engine = _get_engine()

    client = mqtt.Client(client_id="telemetry-subscriber", protocol=mqtt.MQTTv5)
    client.user_data_set({"engine": engine})
    client.on_message = on_message
    client.connect(broker, port, keepalive=60)
    client.subscribe(TOPIC_PATTERN, qos=1)

    print(f"Listening on {broker}:{port} topic '{TOPIC_PATTERN}'")
    client.loop_forever()


def main():
    parser = argparse.ArgumentParser(description="Subscribe to instrument telemetry and ingest to DB.")
    parser.add_argument("--broker", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=1883)
    args = parser.parse_args()

    run_subscriber(args.broker, args.port)


if __name__ == "__main__":
    main()
