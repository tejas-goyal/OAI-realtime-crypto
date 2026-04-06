"""Feature computation engine + Kafka consumer for crypto tick data.

Exports TickWindow for reuse by replay.py. When run as main, acts as a Kafka
consumer that reads ticks.raw, computes features, and writes to ticks.features + Parquet.
"""

import argparse
import json
import math
import os
import signal
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from confluent_kafka import Consumer, Producer, KafkaError

ROOT = Path(__file__).resolve().parent.parent
with open(ROOT / "config.yaml") as f:
    CFG = yaml.safe_load(f)

if os.environ.get("KAFKA_BOOTSTRAP_SERVERS"):
    CFG["kafka"]["bootstrap_servers"] = os.environ["KAFKA_BOOTSTRAP_SERVERS"]

WINDOW_SIZES = CFG["features"]["window_sizes"]  # [30, 60, 300]


def parse_ts(ts_str: str) -> float:
    """Parse ISO 8601 timestamp to epoch seconds (float)."""
    # Handle nanosecond precision by truncating to microseconds
    s = ts_str.replace("Z", "+00:00")
    if "." in s:
        frac_and_tz = s.split(".")[-1]
        # Separate fractional seconds from timezone
        if "+" in frac_and_tz:
            frac, tz = frac_and_tz.split("+", 1)
            s = s.split(".")[0] + "." + frac[:6] + "+" + tz
        elif frac_and_tz.endswith("+00:00"):
            frac = frac_and_tz[:-6]
            s = s.split(".")[0] + "." + frac[:6] + "+00:00"
    return datetime.fromisoformat(s).timestamp()


class TickWindow:
    """Rolling window feature computer. Deterministic: same input order -> same output.

    Usage:
        tw = TickWindow()
        for tick in ticks:
            features = tw.add_tick(tick)
            if features is not None:
                # process features
    """

    def __init__(self, window_sizes: list[int] | None = None):
        self.window_sizes = window_sizes or WINDOW_SIZES
        self.max_window = max(self.window_sizes)
        # Deque of (epoch_ts, midprice, log_return, spread)
        self._buf = deque()
        self._prev_mid = None

    def add_tick(self, tick: dict) -> dict | None:
        """Process one raw tick. Returns feature dict or None if < 2 ticks seen."""
        ts = parse_ts(tick["timestamp"])
        bid = float(tick["best_bid"])
        ask = float(tick["best_ask"])
        mid = (bid + ask) / 2.0
        spread = ask - bid

        # Log return vs previous midprice
        if self._prev_mid and self._prev_mid > 0:
            ret = math.log(mid / self._prev_mid)
        else:
            ret = 0.0
        self._prev_mid = mid

        self._buf.append((ts, mid, ret, spread))

        # Evict beyond max window
        cutoff = ts - self.max_window
        while self._buf[0][0] < cutoff:
            self._buf.popleft()

        # Need at least 2 data points
        if len(self._buf) < 2:
            return None

        features = {
            "timestamp": tick["timestamp"],
            "product_id": tick["product_id"],
            "price": float(tick["price"]),
            "midprice": mid,
            "midprice_return": ret,
            "bid_ask_spread": spread,
        }

        for w in self.window_sizes:
            win_cutoff = ts - w
            rets, spreads, n = [], [], 0
            for t, _, r, s in self._buf:
                if t >= win_cutoff:
                    rets.append(r)
                    spreads.append(s)
                    n += 1

            features[f"trade_intensity_{w}s"] = n
            features[f"return_vol_{w}s"] = float(np.std(rets)) if n > 1 else 0.0
            features[f"spread_mean_{w}s"] = float(np.mean(spreads)) if n > 0 else 0.0

        return features


def run_consumer(topic_in: str, topic_out: str, parquet_path: Path, duration: int | None):
    """Kafka consumer loop: ticks.raw -> TickWindow -> ticks.features + Parquet."""
    bootstrap = CFG["kafka"]["bootstrap_servers"]

    consumer = Consumer({
        "bootstrap.servers": bootstrap,
        "group.id": "featurizer",
        "auto.offset.reset": "earliest",
    })
    consumer.subscribe([topic_in])

    producer = Producer({"bootstrap.servers": bootstrap})

    tw = TickWindow()
    records = []
    stop = False

    def handle_signal(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    import time
    deadline = time.time() + duration if duration else float("inf")
    count, produced = 0, 0

    print(f"Consuming from '{topic_in}', producing to '{topic_out}'...")

    while not stop and time.time() < deadline:
        msg = consumer.poll(timeout=2.0)
        if msg is None:
            continue
        if msg.error():
            if msg.error().code() == KafkaError._PARTITION_EOF:
                continue
            print(f"Consumer error: {msg.error()}")
            break

        tick = json.loads(msg.value().decode())
        count += 1
        features = tw.add_tick(tick)

        if features:
            payload = json.dumps(features)
            producer.produce(topic_out, value=payload.encode())
            records.append(features)
            produced += 1

            if produced % 100 == 0:
                producer.poll(0)
                print(f"  {count} ticks consumed, {produced} features produced")

    consumer.close()
    producer.flush(timeout=10)

    # Write Parquet
    if records:
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(records)
        df.to_parquet(parquet_path, index=False)
        print(f"Wrote {len(df)} features to {parquet_path}")
    else:
        print("No features produced.")

    print(f"Done. {count} ticks consumed, {produced} features produced.")


def main():
    parser = argparse.ArgumentParser(description="Featurizer: ticks.raw -> ticks.features")
    parser.add_argument("--topic_in", default=CFG["kafka"]["topics"]["raw"])
    parser.add_argument("--topic_out", default=CFG["kafka"]["topics"]["features"])
    parser.add_argument("--out", default="data/processed/features.parquet", help="Parquet output")
    parser.add_argument("--duration", type=int, default=None, help="Max seconds to run")
    args = parser.parse_args()
    run_consumer(args.topic_in, args.topic_out, ROOT / args.out, args.duration)


if __name__ == "__main__":
    main()
