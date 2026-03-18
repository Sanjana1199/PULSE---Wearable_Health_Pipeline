"""
Kafka Producer — Simulate real-time wearable data streaming

In production, a Fitbit/Apple Watch sends heart rate readings directly
to a Kafka topic via an API. We don't have a real wearable, so this
script simulates it by reading our CSV data and sending one row at a
time to Kafka with a small delay between each.

What is a Kafka Producer?
- A producer SENDS messages to a Kafka topic
- Each message is one heart rate reading (JSON format)
- The topic acts like a queue: messages pile up until a consumer reads them
- Multiple consumers can read the same topic independently

How this script works:
1. Read heart rate CSV (synthetic data with labeled anomalies)
2. For each row, create a JSON message
3. Send it to the "raw.heartrate" Kafka topic
4. Wait a small delay to simulate real-time pacing
5. Repeat until all data is sent (or you stop the script)
"""

import json
import time
import csv
from pathlib import Path
from datetime import datetime

from kafka import KafkaProducer

# ── Config ─────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "heart_rate.csv"

KAFKA_BROKER = "localhost:9092"   # Where Kafka is running
TOPIC_NAME = "raw.heartrate"     # The "mailbox" we send messages to

# How fast to send messages (seconds between each)
# 0.01 = 100 messages/second (fast demo)
# 1.0 = 1 message/second (realistic pace)
SEND_DELAY = 0.01


def create_producer() -> KafkaProducer:
    """
    Create a Kafka producer connection.

    value_serializer: tells Kafka how to convert our Python dict
    into bytes for transmission. We use JSON encoding.

    Think of it like: Python dict → JSON string → bytes
    The consumer will do the reverse: bytes → JSON string → Python dict
    """
    return KafkaProducer(
        bootstrap_servers=[KAFKA_BROKER],
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )


def stream_heart_rate(
    producer: KafkaProducer,
    max_messages: int = 10000,
    delay: float = SEND_DELAY,
):
    """
    Read heart rate CSV and send each row to Kafka.

    Each message looks like:
    {
        "user_id": "user_001",
        "timestamp": "2024-03-01 00:00:00",
        "heart_rate": 66.8,
        "is_anomaly": 0,
        "produced_at": "2026-03-16 20:00:01"  # when we sent it
    }

    The "produced_at" field is added by us — it records when the
    message was actually sent, which is useful for measuring latency
    (how long between sending and processing).
    """
    print(f"Reading data from: {DATA_FILE}")
    print(f"Sending to topic: {TOPIC_NAME}")
    print(f"Delay between messages: {delay}s")
    print(f"Max messages: {max_messages}\n")

    sent = 0
    anomalies_sent = 0

    with open(DATA_FILE, "r") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if sent >= max_messages:
                break

            # Build the message payload
            message = {
                "user_id": row["user_id"],
                "timestamp": row["timestamp"],
                "heart_rate": float(row["heart_rate"]),
                "is_anomaly": int(row["is_anomaly"]),
                "produced_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }

            # .send() puts the message into Kafka
            # The topic is like a mailbox name
            # key=user_id ensures all messages for the same user
            # go to the same Kafka partition (keeps them in order)
            producer.send(
                TOPIC_NAME,
                value=message,
                key=row["user_id"].encode("utf-8"),
            )

            sent += 1
            if message["is_anomaly"] == 1:
                anomalies_sent += 1

            # Print progress every 1000 messages
            if sent % 1000 == 0:
                print(f"  Sent {sent:,} messages "
                      f"({anomalies_sent} anomalies) | "
                      f"Last: {message['user_id']} HR={message['heart_rate']}")

            time.sleep(delay)

    # .flush() ensures all messages are actually sent before we exit
    # Without flush, some messages might still be in the local buffer
    producer.flush()

    print(f"\nDone! Sent {sent:,} messages ({anomalies_sent} anomalies)")


def main():
    print("=" * 60)
    print("KAFKA PRODUCER — Wearable Heart Rate Stream")
    print("=" * 60)

    producer = create_producer()
    stream_heart_rate(producer, max_messages=10000, delay=SEND_DELAY)
    producer.close()


if __name__ == "__main__":
    main()
