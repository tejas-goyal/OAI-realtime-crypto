# Crypto Volatility Real-Time Tracker

Real-time pipeline: Coinbase WebSocket -> Kafka -> Feature Engineering -> ML Volatility Detection

## Setup

```bash
# 1. Copy env template and add your Coinbase API keys
cp .env.example .env

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Start infrastructure (Kafka + Kafka UI + MLflow)
docker compose -f docker/compose.yaml up -d
```

## Quick Commands

```bash
# Ingest 15 minutes of ticks
python scripts/ws_ingest.py --pair BTC-USD --minutes 15

# Validate Kafka stream
python scripts/kafka_consume_check.py --topic ticks.raw --min 100

# Build features (Milestone 2)
python features/featurizer.py --topic_in ticks.raw --topic_out ticks.features

# Replay raw data to verify feature consistency (Milestone 2)
python scripts/replay.py --raw data/raw/BTC-USD.ndjson --out data/processed/features.parquet

# Train models (Milestone 3)
python models/train.py --features data/processed/features.parquet

# Run inference (Milestone 3)
python models/infer.py --features data/processed/features_test.parquet
```

## Services

| Service | URL |
|---------|-----|
| Kafka UI | http://localhost:8070 |
| MLflow | http://localhost:5001 |

## Build Ingestor Container

```bash
docker build -f docker/Dockerfile.ingestor -t crypto-ingestor .
docker run --env-file .env --network host crypto-ingestor
```
