"""Persist option-chain snapshots to disk (CSV / Parquet / JSON).

Files are written under a dated directory so repeated runs build a time series
that can be replayed for backtesting or intraday analysis.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Optional

import pandas as pd


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_chain(
    df: pd.DataFrame,
    out_dir: str,
    *,
    underlying: str,
    expiry: str,
    fmt: str = "csv",
    analytics: Optional[dict] = None,
) -> dict:
    """Write a chain snapshot and optional analytics sidecar. Returns paths."""
    day_dir = os.path.join(out_dir, underlying, expiry)
    os.makedirs(day_dir, exist_ok=True)
    stamp = _stamp()
    base = os.path.join(day_dir, f"{underlying}_{expiry}_{stamp}")

    paths: dict = {}
    if fmt == "parquet":
        path = f"{base}.parquet"
        df.to_parquet(path, index=False)
    else:
        path = f"{base}.csv"
        df.to_csv(path, index=False)
    paths["chain"] = path

    if analytics is not None:
        apath = f"{base}_analytics.json"
        with open(apath, "w") as fh:
            json.dump(analytics, fh, indent=2, default=str)
        paths["analytics"] = apath

    return paths


def append_timeseries(df: pd.DataFrame, out_dir: str, underlying: str) -> str:
    """Append the snapshot to a rolling per-underlying time-series CSV."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{underlying}_timeseries.csv")
    header = not os.path.exists(path)
    df.to_csv(path, mode="a", header=header, index=False)
    return path
