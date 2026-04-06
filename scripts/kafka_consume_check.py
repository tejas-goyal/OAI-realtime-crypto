"""Kafka consumer check: consume messages from a topic and validate the stream."""

import argparse
import json
import os
import sys
from pathlib import Path

import yaml
from confluent_kafka import Consumer, KafkaError

ROOT = Path(__file__).resolve().parent.parent
with open(ROOT / "config.yaml") as f:
    CFG = yaml.safe_load(f)

if os.environ.get("KAFKA_BOOTSTRAP_SERVERS"):
    CFG["kafka"]["bootstrap_servers"] = os.environ["KAFKA_BOOTSTRAP_SERVERS"]


def check(topic: str, min_messages: int, timeout: float = 30.0):
    """Consume up to min_messages from topic, print sample, exit 0/1."""
    consumer = Consumer({
        "bootstrap.servers": CFG["kafka"]["bootstrap_servers"],
        "group.id": "consume-check",
        "auto.offset.reset": "earliest",
    })
    consumer.subscribe([topic])

    messages = []
    try:
        while len(messages) < min_messages:
            msg = consumer.poll(timeout=timeout)
            if msg is None:
                print(f"Timed out after {timeout}s with {len(messages)} messages")
                break
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    break
                print(f"Error: {msg.error()}")
                break
            messages.append(json.loads(msg.value().decode()))
    finally:
        consumer.close()

    print(f"\nReceived: {len(messages)} messages from '{topic}'")
    if messages:
        print(f"Sample (first): {json.dumps(messages[0], indent=2)}")
        if len(messages) > 1:
            print(f"Sample (last):  {json.dumps(messages[-1], indent=2)}")

    if len(messages) >= min_messages:
        print(f"\nPASS: >= {min_messages} messages")
        sys.exit(0)
    else:
        print(f"\nFAIL: expected >= {min_messages}, got {len(messages)}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Kafka consumer check")
    parser.add_argument("--topic", default="ticks.raw", help="Kafka topic")
    parser.add_argument("--min", type=int, default=100, help="Min messages expected")
    parser.add_argument("--timeout", type=float, default=30.0, help="Poll timeout (s)")
    args = parser.parse_args()
    check(args.topic, args.min, args.timeout)


if __name__ == "__main__":
    main()
