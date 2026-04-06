"""Train baseline (z-score) and ML (XGBoost) models for volatility spike detection.

Computes forward-looking labels, splits chronologically, logs everything to MLflow.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from features.featurizer import parse_ts

with open(ROOT / "config.yaml") as f:
    CFG = yaml.safe_load(f)

HORIZON = CFG["features"]["horizon"]  # 60s
ARTIFACT_DIR = ROOT / "models" / "artifacts"
FEATURE_COLS = [
    "midprice_return", "bid_ask_spread",
    "trade_intensity_30s", "return_vol_30s", "spread_mean_30s",
    "trade_intensity_60s", "return_vol_60s", "spread_mean_60s",
    "trade_intensity_300s", "return_vol_300s", "spread_mean_300s",
]


def compute_labels(df: pd.DataFrame, horizon: int, tau: float) -> pd.DataFrame:
    """Compute forward-looking volatility labels using binary search. O(n log n).

    For each tick i, sigma_future = std of midprice_returns in (t_i, t_i + horizon].
    is_spike = 1 if sigma_future >= tau.
    """
    epochs = df["timestamp"].apply(parse_ts).values
    returns = df["midprice_return"].values
    n = len(df)

    sigma_future = np.full(n, np.nan)
    for i in range(n):
        # Binary search for end of forward window
        end = np.searchsorted(epochs, epochs[i] + horizon, side="right")
        window = returns[i + 1 : end]  # exclude current tick (forward-looking)
        if len(window) >= 2:
            sigma_future[i] = np.std(window)

    df = df.copy()
    df["sigma_future"] = sigma_future
    df["is_spike"] = (sigma_future >= tau).astype(int)
    return df.dropna(subset=["sigma_future"]).reset_index(drop=True)


def time_split(df: pd.DataFrame, train_frac=0.6, val_frac=0.2):
    """Chronological train/val/test split."""
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]


def train_baseline(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """Z-score baseline: predict spike if return_vol_60s z-score exceeds threshold."""
    vol_col = "return_vol_60s"
    mu, sigma = train[vol_col].mean(), train[vol_col].std()

    def score(df):
        return (df[vol_col] - mu) / sigma if sigma > 0 else np.zeros(len(df))

    # Find best z-threshold on validation set via F1
    val_scores = score(val)
    best_z, best_f1 = 1.0, 0.0
    for z in np.arange(0.5, 3.5, 0.1):
        preds = (val_scores >= z).astype(int)
        f1 = f1_score(val["is_spike"], preds, zero_division=0)
        if f1 > best_f1:
            best_z, best_f1 = z, f1

    # Evaluate on test
    test_scores = score(test)
    test_preds = (test_scores >= best_z).astype(int)
    pr_auc = average_precision_score(test["is_spike"], test_scores)
    f1 = f1_score(test["is_spike"], test_preds, zero_division=0)

    with mlflow.start_run(run_name="baseline-zscore"):
        mlflow.log_params({"model": "z-score", "feature": vol_col, "z_threshold": round(best_z, 2),
                           "train_mu": round(mu, 10), "train_sigma": round(sigma, 10)})
        mlflow.log_metrics({"PR_AUC": pr_auc, "F1": f1, "test_size": len(test),
                            "spike_rate_test": test["is_spike"].mean()})
        # Save baseline params
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        params = {"model": "z-score", "feature": vol_col, "z_threshold": best_z, "mu": mu, "sigma": sigma}
        params_path = ARTIFACT_DIR / "baseline_params.json"
        params_path.write_text(json.dumps(params))
        mlflow.log_artifact(str(params_path))

    print(f"  Baseline z-score: PR-AUC={pr_auc:.4f}, F1={f1:.4f}, z_threshold={best_z:.1f}")
    return pr_auc


def train_xgboost(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """XGBoost classifier with class-weight balancing."""
    X_train, y_train = train[FEATURE_COLS], train["is_spike"]
    X_val, y_val = val[FEATURE_COLS], val["is_spike"]
    X_test, y_test = test[FEATURE_COLS], test["is_spike"]

    # Handle class imbalance
    n_neg, n_pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos = n_neg / n_pos if n_pos > 0 else 1.0

    model = XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        scale_pos_weight=scale_pos, eval_metric="aucpr",
        early_stopping_rounds=10, random_state=42,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    # Evaluate on test
    test_probs = model.predict_proba(X_test)[:, 1]
    test_preds = model.predict(X_test)
    pr_auc = average_precision_score(y_test, test_probs)
    f1 = f1_score(y_test, test_preds, zero_division=0)

    with mlflow.start_run(run_name="xgboost"):
        mlflow.log_params({"model": "xgboost", "n_estimators": 100, "max_depth": 4,
                           "learning_rate": 0.1, "scale_pos_weight": round(scale_pos, 2)})
        mlflow.log_metrics({"PR_AUC": pr_auc, "F1": f1, "test_size": len(test),
                            "spike_rate_test": y_test.mean()})
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        model_path = ARTIFACT_DIR / "xgboost_model.json"
        model.save_model(str(model_path))
        mlflow.log_artifact(str(model_path))

    print(f"  XGBoost: PR-AUC={pr_auc:.4f}, F1={f1:.4f}")
    return pr_auc, model


def generate_drift_report(train: pd.DataFrame, test: pd.DataFrame):
    """Evidently report: test vs training distribution."""
    from evidently import Report
    from evidently.presets import DataDriftPreset, DataSummaryPreset

    report = Report([DataDriftPreset(), DataSummaryPreset()])
    snapshot = report.run(
        reference_data=train[FEATURE_COLS],
        current_data=test[FEATURE_COLS],
    )
    out = ROOT / "reports" / "evidently" / "train_vs_test_drift.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(out))
    print(f"  Evidently report: {out}")


def main():
    parser = argparse.ArgumentParser(description="Train volatility spike models")
    parser.add_argument("--features", default="data/processed/features.parquet")
    parser.add_argument("--tau", type=float, default=None, help="Spike threshold (default: P90)")
    args = parser.parse_args()

    mlflow.set_tracking_uri(CFG["mlflow"]["tracking_uri"])
    mlflow.set_experiment(CFG["mlflow"]["experiment_name"])

    # Load and label data
    df = pd.read_parquet(ROOT / args.features)
    print(f"Loaded {len(df)} feature rows")

    tau = args.tau or df["return_vol_60s"].quantile(0.90)
    print(f"Using tau={tau:.10f} (P90)" if args.tau is None else f"Using tau={tau}")

    df = compute_labels(df, HORIZON, tau)
    print(f"After labeling: {len(df)} rows, spike rate: {df['is_spike'].mean():.1%}")

    train, val, test = time_split(df)
    print(f"Split: train={len(train)} (spike={train['is_spike'].mean():.1%}), "
          f"val={len(val)} (spike={val['is_spike'].mean():.1%}), "
          f"test={len(test)} (spike={test['is_spike'].mean():.1%})")

    if test["is_spike"].sum() == 0:
        print("WARNING: No spikes in test set — PR-AUC will be undefined. "
              "Collect more data (15+ min) for meaningful evaluation.")

    # Save test features for infer.py
    test_path = ROOT / "data" / "processed" / "features_test.parquet"
    test.to_parquet(test_path, index=False)

    # Train models
    print("\nTraining baseline...")
    train_baseline(train, val, test)

    print("\nTraining XGBoost...")
    train_xgboost(train, val, test)

    # Drift report
    print("\nGenerating Evidently report...")
    generate_drift_report(train, test)

    print(f"\nDone. Check MLflow at {CFG['mlflow']['tracking_uri']}")


if __name__ == "__main__":
    main()
