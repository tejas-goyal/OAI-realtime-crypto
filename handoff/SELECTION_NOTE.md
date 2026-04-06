# Team Handoff Note

**Author**: Tejas Goyal (tejasgoy)
**Date**: April 2026
**Selection**: Selected-base

## Steps to Use This Base

1. Start infrastructure:
   ```bash
   docker-compose -f docker/compose.yaml up -d
   ```

2. Install dependencies:
   ```bash
   uv venv --python 3.12 .venv && source .venv/bin/activate
   uv pip install -r requirements.txt
   ```

3. Set up API keys:
   ```bash
   cp .env.example .env
   # Edit .env with your Coinbase API credentials
   ```

4. Collect fresh data:
   ```bash
   python scripts/ws_ingest.py --pair BTC-USD --minutes 15
   ```

5. Build features:
   ```bash
   python scripts/replay.py --raw data/raw/BTC-USD.ndjson --out data/processed/features.parquet
   ```

6. Train models:
   ```bash
   python models/train.py --features data/processed/features.parquet
   ```

7. Run inference:
   ```bash
   python models/infer.py --features data/processed/features_test.parquet
   ```

## Contents

- `docker/` — Compose + Dockerfile for Kafka (KRaft), Kafka UI, MLflow
- `docs/` — Scoping brief, feature spec, model card
- `models/artifacts/` — Trained baseline + XGBoost model files
- `reports/` — Model evaluation PDF, Evidently drift reports
- `data_raw_slice/` — 10-minute raw data slice (2,737 ticks) + features (2,736 rows)
- `predictions.csv` — Model predictions on test set
- `requirements.txt` — All Python dependencies
- `.env.example` — Template for API credentials
