# Model Card v1: Crypto Volatility Spike Detector

## Model Details

- **Task**: Binary classification — predict whether a volatility spike will occur in the next 60 seconds
- **Models trained**:
  - **Baseline**: Z-score rule on `return_vol_60s` (threshold tuned on validation set)
  - **ML model**: XGBoost classifier with class-weight balancing
- **Input**: 11 windowed features computed from BTC-USD ticker data (see `docs/feature_spec.md`)
- **Output**: `spike_prob` (continuous score), `spike_pred` (binary 0/1)
- **Framework**: scikit-learn 1.8, XGBoost 3.2, MLflow 3.10

## Intended Use

- **Primary**: Educational demonstration of a real-time ML pipeline for financial data
- **Scope**: BTC-USD market only, using public Coinbase ticker data
- **Not intended for**: Live trading, financial advice, or production deployment

## Training Data

- **Source**: Coinbase Advanced Trade WebSocket (`ticker` channel, BTC-USD)
- **Volume**: 3,826 feature rows from 15 minutes of live data (collected 2026-04-05)
- **Split**: 60% train / 20% validation / 20% test (chronological, no shuffling)
- **Label**: `is_spike = 1` if forward 60s return volatility >= tau
- **Threshold**: tau = 0.0000456663 (P90 of observed 60s return volatility)
- **Overall spike rate**: 8.0%

### Split Distribution

| Split | Rows | Spike Rate | Notes |
|-------|------|------------|-------|
| Train | 2,294 | 13.3% | Volatility higher in early period |
| Validation | 765 | 0.0% | Market calmed mid-session |
| Test | 765 | 0.4% | Only 3 spike events |

## Metrics

| Model | PR-AUC | F1 | Notes |
|-------|--------|----|-------|
| Z-score baseline | 0.0042 | 0.0000 | Conservative: predicts 0 spikes |
| XGBoost | 0.0039 | 0.0078 | Aggressive: over-predicts spikes |

**Analysis**: Both models show low PR-AUC on this dataset. The root cause is **temporal non-stationarity** — volatility spikes clustered in the first 10 minutes (train period), while the test period was comparatively calm (0.4% spike rate vs 13.3% in train). This is a realistic challenge with financial data: market regimes shift, and chronological splits expose this drift. The Evidently report (`reports/evidently/train_vs_test_drift.html`) confirms significant feature drift between train and test periods.

**What would improve metrics**: Longer data collection (hours, not minutes) to capture multiple volatility regimes across all splits; adaptive thresholding; or regime-aware modeling.

## Performance Characteristics

- **Inference speed**: 0.0000x real-time (765 rows in 3.5ms) — well within the < 2x requirement
- **Feature computation**: ~4.3 ticks/second throughput in the featurizer

## Limitations

- **Non-stationarity**: The 15-minute collection window captured a single regime transition (volatile → calm). Models trained on one regime do not generalize to another without retraining.
- **Small test set positives**: Only 3 spike events in the test set makes PR-AUC noisy and unreliable as a point estimate.
- **Single pair**: Only trained on BTC-USD; behavior on other pairs is untested.
- **No feature selection**: All 11 features used without ablation study; some may add noise.

## Ethical Considerations

- This model uses **public market data only** — no private or privileged information
- **Not suitable for automated trading** — intended for educational and research purposes only
- Model predictions should not be interpreted as financial advice
- Users should be aware of the inherent unpredictability of financial markets

## Monitoring

- **Drift detection**: Evidently reports compare feature distributions between training and test data (saved to `reports/evidently/`)
- **Experiment tracking**: All runs, parameters, and metrics logged to MLflow
