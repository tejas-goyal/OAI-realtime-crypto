# Feature Specification

## Target Definition

- **Target horizon**: 60 seconds
- **Volatility proxy**: Rolling standard deviation of log midprice returns over the next 60s window (forward-looking)
- **Label definition**: `is_spike = 1` if `sigma_future >= tau`, else `0`
- **Chosen threshold tau**: `0.0000456663` (P90 of observed 60s return volatility, 15-min dataset)
  - Justified via percentile analysis in `notebooks/eda.ipynb`
  - Yields ~8% positive rate overall (non-uniform across chronological splits due to market non-stationarity)

## Input Data

Raw ticks from Coinbase Advanced Trade WebSocket (`ticker` channel):

| Field | Type | Description |
|-------|------|-------------|
| `timestamp` | string | ISO 8601 with nanosecond precision |
| `product_id` | string | Trading pair (e.g., BTC-USD) |
| `price` | string | Last trade price |
| `best_bid` | string | Best bid price |
| `best_ask` | string | Best ask price |
| `best_bid_quantity` | string | Quantity at best bid |
| `best_ask_quantity` | string | Quantity at best ask |
| `volume_24_h` | string | 24-hour volume |

## Computed Features

All features are computed by `features/featurizer.py` using the `TickWindow` class. Window sizes: 30s, 60s, 300s.

| Feature | Formula | Description |
|---------|---------|-------------|
| `midprice` | `(best_bid + best_ask) / 2` | Mid-market price |
| `midprice_return` | `log(mid_t / mid_{t-1})` | Log return vs previous tick |
| `bid_ask_spread` | `best_ask - best_bid` | Instantaneous spread |
| `trade_intensity_{W}s` | Count of ticks in last W seconds | Market activity proxy |
| `return_vol_{W}s` | `std(midprice_returns)` over last W seconds | Historical volatility |
| `spread_mean_{W}s` | `mean(bid_ask_spread)` over last W seconds | Average spread |

Where `W` is each of `[30, 60, 300]`, producing 9 windowed features + 3 instantaneous features + 2 metadata fields = 15 columns total.

## Label Construction (in `models/train.py`)

The label is **not** computed in the featurizer (to avoid look-ahead bias). It is computed offline:

```
sigma_future_i = std(midprice_returns[i : i + horizon_ticks])
is_spike_i = 1 if sigma_future_i >= tau else 0
```

## Replay Consistency

`scripts/replay.py` imports `TickWindow` from `features/featurizer.py` and produces byte-identical Parquet output given the same raw NDJSON input. Verified via automated comparison.
