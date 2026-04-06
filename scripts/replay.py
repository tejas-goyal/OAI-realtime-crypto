"""Replay raw NDJSON tick data through the featurizer to regenerate features.

Uses the same TickWindow as the live Kafka consumer to guarantee identical output.
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import pandas as pd

# Add project root to path for features import
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from features.featurizer import TickWindow


def replay(raw_paths: list[str], out_path: Path):
    """Read NDJSON files, run through TickWindow, write Parquet."""
    tw = TickWindow()
    records = []

    # Expand globs and sort for determinism
    files = sorted({p for pattern in raw_paths for p in glob.glob(pattern)})
    if not files:
        print(f"No files matched: {raw_paths}")
        sys.exit(1)

    total_ticks = 0
    for fpath in files:
        print(f"Reading {fpath}...")
        with open(fpath) as f:
            for line in f:
                tick = json.loads(line.strip())
                total_ticks += 1
                feat = tw.add_tick(tick)
                if feat:
                    records.append(feat)

    if records:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(records)
        df.to_parquet(out_path, index=False)
        print(f"Wrote {len(df)} features to {out_path}")
    else:
        print("No features produced.")

    print(f"Done. {total_ticks} ticks replayed, {len(records)} features produced.")


def main():
    parser = argparse.ArgumentParser(description="Replay raw ticks -> features")
    parser.add_argument("--raw", nargs="+", required=True, help="Raw NDJSON file(s) or glob")
    parser.add_argument("--out", default="data/processed/features.parquet", help="Output Parquet")
    args = parser.parse_args()
    replay(args.raw, ROOT / args.out)


if __name__ == "__main__":
    main()
