# Scoping Brief: Crypto Volatility Spike Detection

## Use Case
Detect short-term volatility spikes in cryptocurrency markets (BTC-USD) using real-time streaming data. The system ingests live ticker data from Coinbase, computes rolling features, and classifies whether a volatility spike will occur within the next 60 seconds.

## Prediction Goal
Given the current state of the market (price, spread, recent trade intensity, rolling volatility), predict whether the standard deviation of midprice returns over the **next 60 seconds** will exceed a threshold tau — indicating a volatility spike.

- **Target horizon**: 60 seconds
- **Volatility proxy**: Rolling standard deviation of log midprice returns over the forward 60s window
- **Label**: Binary — `is_spike = 1` if `sigma_future >= tau`, else `0`
- **Threshold tau**: To be determined via EDA percentile analysis (Milestone 2)

## Success Metric
- **Primary**: PR-AUC (Precision-Recall Area Under Curve) — chosen because volatility spikes are rare events (class imbalance expected), and PR-AUC is more informative than ROC-AUC for imbalanced problems
- **Secondary**: F1-score at the operating threshold

## Risk Assumptions
| Risk | Mitigation |
|------|------------|
| **Data quality**: WebSocket disconnects cause gaps | Reconnect with exponential backoff + heartbeat monitoring; log gaps for analysis |
| **Label leakage**: Future information leaking into features | Features use only past/current data; labels computed separately in training pipeline |
| **Non-stationarity**: Market regime changes over time | Time-based train/val/test splits (no shuffling); monitor drift with Evidently |
| **Class imbalance**: Spikes are rare (~5-10% of windows) | Use PR-AUC, not accuracy; consider class weighting in model training |
| **Latency**: Feature computation too slow for real-time | Featurizer uses efficient rolling window (deques); inference must complete in <2x real-time |

## Scope Boundaries
- **In scope**: BTC-USD ticker data, windowed statistical features, binary spike classification
- **Out of scope**: Multi-asset correlation, order book depth beyond L1, trade execution, portfolio management
- **Data**: Public market data only — no trades placed
