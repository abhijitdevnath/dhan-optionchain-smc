"""Resolve underlying security IDs / lot sizes from the Dhan instrument master.

The detailed scrip master is a large (~37MB) CSV published by Dhan:
    https://images.dhan.co/api-data/api-scrip-master-detailed.csv

We download it once, cache it locally, and use it to:
  * resolve the security id + segment of an index underlying by name, and
  * derive the prevailing lot size and observed strike step for an expiry.

This keeps the system correct even when lot sizes are revised by the exchange.
Network access is optional: if the CSV cannot be fetched, callers fall back to
the static :data:`dhan_optionchain.config.INDEX_REGISTRY`.
"""

from __future__ import annotations

import os
import time
from typing import Optional

import pandas as pd

DETAILED_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master-detailed.csv"
COMPACT_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"


def _cache_path(cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, "dhan_scrip_master_detailed.csv")


def load_master(cache_dir: str = ".cache", max_age_hours: float = 24.0,
                url: str = DETAILED_MASTER_URL) -> pd.DataFrame:
    """Load the instrument master, downloading + caching if stale/missing."""
    path = _cache_path(cache_dir)
    fresh = (
        os.path.exists(path)
        and (time.time() - os.path.getmtime(path)) < max_age_hours * 3600
    )
    if not fresh:
        import requests

        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        with open(path, "wb") as fh:
            fh.write(resp.content)
    return pd.read_csv(path, low_memory=False)


def resolve_underlying(master: pd.DataFrame, symbol: str) -> Optional[dict]:
    """Find the index underlying row for `symbol` (e.g. 'NIFTY').

    Returns a dict with security_id, segment and a human name, or None.
    """
    sym = symbol.strip().upper()
    # Index underlyings live in the IDX_I segment with INSTRUMENT == 'INDEX'.
    cols = {c.upper(): c for c in master.columns}
    inst_col = cols.get("INSTRUMENT")
    usym_col = cols.get("UNDERLYING_SYMBOL") or cols.get("SYMBOL_NAME")
    secid_col = cols.get("SECURITY_ID")
    seg_col = cols.get("SEGMENT") or cols.get("EXCH_ID")
    disp_col = cols.get("DISPLAY_NAME") or cols.get("SYMBOL_NAME")
    if not (inst_col and secid_col):
        return None

    df = master
    idx = df[df[inst_col].astype(str).str.upper().isin(["INDEX", "IDX", "INDICES"])]
    if usym_col is not None and not idx.empty:
        match = idx[idx[usym_col].astype(str).str.upper() == sym]
        if match.empty:
            match = idx[idx[usym_col].astype(str).str.upper().str.replace(" ", "") == sym]
        if not match.empty:
            row = match.iloc[0]
            return {
                "security_id": int(row[secid_col]),
                "segment": str(row[seg_col]) if seg_col else "IDX_I",
                "name": str(row[disp_col]) if disp_col else sym,
            }
    return None


def resolve_lot_and_step(master: pd.DataFrame, underlying_symbol: str,
                         expiry: Optional[str] = None) -> dict:
    """Derive lot size and observed strike step for an underlying's options."""
    cols = {c.upper(): c for c in master.columns}
    usym_col = cols.get("UNDERLYING_SYMBOL")
    lot_col = cols.get("LOT_SIZE")
    strike_col = cols.get("STRIKE_PRICE")
    otype_col = cols.get("OPTION_TYPE")
    exp_col = cols.get("SM_EXPIRY_DATE")
    out: dict = {"lot_size": None, "strike_step": None}
    if not (usym_col and otype_col):
        return out

    sym = underlying_symbol.strip().upper()
    opts = master[
        (master[usym_col].astype(str).str.upper() == sym)
        & (master[otype_col].astype(str).str.upper().isin(["CE", "PE"]))
    ]
    if opts.empty:
        return out
    if expiry and exp_col is not None:
        same = opts[opts[exp_col].astype(str).str.startswith(expiry)]
        if not same.empty:
            opts = same
    if lot_col is not None and not opts[lot_col].dropna().empty:
        out["lot_size"] = int(opts[lot_col].dropna().mode().iloc[0])
    if strike_col is not None:
        strikes = sorted(set(pd.to_numeric(opts[strike_col], errors="coerce").dropna()))
        if len(strikes) > 1:
            diffs = [round(b - a, 4) for a, b in zip(strikes, strikes[1:]) if b > a]
            if diffs:
                out["strike_step"] = min(diffs)
    return out
