"""Coinbase Advanced Trade WebSocket ingestor -> Kafka producer + NDJSON mirror."""

import asyncio
import argparse
import base64
import json
import logging
import os
import secrets
import signal
import time
from pathlib import Path

import jwt as pyjwt
import websockets
import yaml
from confluent_kafka import Producer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
with open(ROOT / "config.yaml") as f:
    CFG = yaml.safe_load(f)

# Allow env var override for Docker network
if os.environ.get("KAFKA_BOOTSTRAP_SERVERS"):
    CFG["kafka"]["bootstrap_servers"] = os.environ["KAFKA_BOOTSTRAP_SERVERS"]


def build_jwt() -> str:
    """Build Ed25519 (EdDSA) JWT for Coinbase Advanced Trade WebSocket auth."""
    api_key = os.environ["COINBASE_API_KEY"]
    api_secret = os.environ["COINBASE_API_SECRET"]
    # CDP Ed25519 key: base64-encoded 64 bytes (32-byte seed + 32-byte public key)
    key_bytes = base64.b64decode(api_secret)
    private_key = Ed25519PrivateKey.from_private_bytes(key_bytes[:32])
    now = int(time.time())
    return pyjwt.encode(
        {"sub": api_key, "iss": "cdp", "nbf": now, "exp": now + 120},
        private_key,
        algorithm="EdDSA",
        headers={"kid": api_key, "nonce": secrets.token_hex()},
    )


def make_producer() -> Producer:
    return Producer({
        "bootstrap.servers": CFG["kafka"]["bootstrap_servers"],
        "linger.ms": 50,
        "batch.num.messages": 100,
    })


def extract_ticks(msg: dict) -> list[dict]:
    """Flatten Coinbase ticker message into a list of tick records."""
    ticks = []
    for event in msg.get("events", []):
        for t in event.get("tickers", []):
            ticks.append({
                "timestamp": msg["timestamp"],
                "sequence_num": msg.get("sequence_num"),
                "product_id": t["product_id"],
                "price": t["price"],
                "best_bid": t["best_bid"],
                "best_ask": t["best_ask"],
                "best_bid_quantity": t.get("best_bid_quantity"),
                "best_ask_quantity": t.get("best_ask_quantity"),
                "volume_24_h": t["volume_24_h"],
                "high_24_h": t.get("high_24_h"),
                "low_24_h": t.get("low_24_h"),
            })
    return ticks


async def ingest(pairs: list[str], minutes: int):
    """Connect to Coinbase WS, subscribe to ticker, publish to Kafka + NDJSON."""
    producer = make_producer()
    topic = CFG["kafka"]["topics"]["raw"]
    ws_url = CFG["coinbase"]["ws_url"]
    raw_dir = ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    deadline = time.time() + minutes * 60
    stop = asyncio.Event()

    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    backoff, count = 1, 0

    while time.time() < deadline and not stop.is_set():
        try:
            async with websockets.connect(ws_url, ping_interval=20, ping_timeout=10) as ws:
                log.info("Connected to %s", ws_url)
                backoff = 1

                # Subscribe to ticker + heartbeats
                token = build_jwt()
                for channel in ("ticker", "heartbeats"):
                    sub = {"type": "subscribe", "channel": channel, "jwt": token}
                    if channel == "ticker":
                        sub["product_ids"] = pairs
                    await ws.send(json.dumps(sub))
                log.info("Subscribed: ticker=%s, heartbeats=on", pairs)

                while time.time() < deadline and not stop.is_set():
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=30)
                    except asyncio.TimeoutError:
                        log.warning("No messages for 30s, reconnecting...")
                        break

                    msg = json.loads(raw)
                    if msg.get("channel") != "ticker":
                        continue

                    for tick in extract_ticks(msg):
                        payload = json.dumps(tick)
                        producer.produce(topic, value=payload.encode())

                        ndjson_path = raw_dir / f"{tick['product_id']}.ndjson"
                        with open(ndjson_path, "a") as f:
                            f.write(payload + "\n")

                        count += 1
                        if count % 100 == 0:
                            producer.poll(0)
                            log.info("Published %d ticks", count)

        except (websockets.ConnectionClosed, OSError) as e:
            log.warning("Connection lost: %s. Retrying in %ds...", e, backoff)
            await asyncio.sleep(min(backoff, 30))
            backoff = min(backoff * 2, 30)

    producer.flush(timeout=10)
    log.info("Done. Total ticks: %d", count)


def main():
    parser = argparse.ArgumentParser(description="Coinbase WS -> Kafka ingestor")
    parser.add_argument("--pair", default="BTC-USD", help="Comma-separated pairs")
    parser.add_argument("--minutes", type=int, default=15, help="Minutes to ingest")
    args = parser.parse_args()
    asyncio.run(ingest(args.pair.split(","), args.minutes))


if __name__ == "__main__":
    main()
