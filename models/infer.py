"""Score features using a trained model and output predictions.

Loads the XGBoost model (or baseline) from models/artifacts/, scores a Parquet file,
and writes predictions CSV. Reports timing to verify < 2x real-time.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
ARTIFACT_DIR = ROOT / "models" / "artifacts"
FEATURE_COLS = [
    "midprice_return", "bid_ask_spread",
    "trade_intensity_30s", "return_vol_30s", "spread_mean_30s",
    "trade_intensity_60s", "return_vol_60s", "spread_mean_60s",
    "trade_intensity_300s", "return_vol_300s", "spread_mean_300s",
]


def infer_xgboost(df: pd.DataFrame) -> pd.DataFrame:
    """Score with XGBoost model."""
    model_path = ARTIFACT_DIR / "xgboost_model.json"
    model = XGBClassifier()
    model.load_model(str(model_path))

    X = df[FEATURE_COLS]
    probs = model.predict_proba(X)[:, 1]
    preds = model.predict(X)

    df = df.copy()
    df["spike_prob"] = probs
    df["spike_pred"] = preds
    return df


def infer_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """Score with z-score baseline."""
    params_path = ARTIFACT_DIR / "baseline_params.json"
    params = json.loads(params_path.read_text())

    z_scores = (df[params["feature"]] - params["mu"]) / params["sigma"]

    df = df.copy()
    df["spike_prob"] = z_scores  # z-score as continuous score
    df["spike_pred"] = (z_scores >= params["z_threshold"]).astype(int)
    return df


def main():
    parser = argparse.ArgumentParser(description="Score features with trained model")
    parser.add_argument("--features", required=True, help="Input Parquet file")
    parser.add_argument("--model", default="xgboost", choices=["xgboost", "baseline"])
    parser.add_argument("--out", default=None, help="Output CSV (default: data/processed/predictions.csv)")
    args = parser.parse_args()

    df = pd.read_parquet(ROOT / args.features)
    print(f"Loaded {len(df)} rows from {args.features}")

    # Measure data time span for real-time comparison
    from features.featurizer import parse_ts
    if "timestamp" in df.columns:
        epochs = df["timestamp"].apply(parse_ts)
        data_span = epochs.iloc[-1] - epochs.iloc[0]
    else:
        data_span = None

    # Score
    start = time.perf_counter()
    if args.model == "xgboost":
        result = infer_xgboost(df)
    else:
        result = infer_baseline(df)
    elapsed = time.perf_counter() - start

    # Output
    out_path = ROOT / (args.out or "data/processed/predictions.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)

    print(f"Scored {len(result)} rows in {elapsed:.4f}s")
    print(f"Predictions: {result['spike_pred'].sum()} spikes / {len(result)} total")
    print(f"Output: {out_path}")

    if data_span and data_span > 0:
        ratio = elapsed / data_span
        status = "PASS" if ratio < 2.0 else "FAIL"
        print(f"Speed: {ratio:.4f}x real-time ({status}, threshold: < 2.0x)")


if __name__ == "__main__":
    main()
