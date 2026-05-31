"""Chain-level analytics derived from the enriched option table.

Includes metrics traders use to read a chain at a glance:
  * ATM strike, ATM straddle premium and an implied "expected move"
  * Put/Call ratios (open interest and volume based)
  * Max pain strike (the strike of least total option-holder payout)
  * IV skew (OTM put IV minus OTM call IV at a fixed distance)
  * Synthetic forward / futures price via put-call parity at the ATM strike
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def _pivot(df: pd.DataFrame, value: str) -> pd.DataFrame:
    return df.pivot_table(index="strike", columns="option_type", values=value, aggfunc="first")


def max_pain(df: pd.DataFrame) -> Optional[float]:
    """Strike at which total intrinsic payout to option buyers is minimised."""
    oi = _pivot(df, "oi").fillna(0.0)
    if oi.empty or not {"CE", "PE"}.issubset(oi.columns):
        return None
    strikes = oi.index.to_numpy(dtype=float)
    ce_oi = oi["CE"].to_numpy(dtype=float)
    pe_oi = oi["PE"].to_numpy(dtype=float)
    total = []
    for expiry_price in strikes:
        call_pay = np.maximum(expiry_price - strikes, 0.0) * ce_oi
        put_pay = np.maximum(strikes - expiry_price, 0.0) * pe_oi
        total.append(call_pay.sum() + put_pay.sum())
    return float(strikes[int(np.argmin(total))])


def compute_analytics(df: pd.DataFrame, skew_dist_pct: float = 5.0) -> dict:
    """Return a dict of chain-level analytics. Safe on empty/partial chains."""
    if df.empty:
        return {}

    spot = float(df["spot"].iloc[0])
    underlying = str(df["underlying"].iloc[0])
    expiry = str(df["expiry"].iloc[0])
    lot_size = int(df["lot_size"].iloc[0]) if "lot_size" in df else None

    out: dict = {
        "underlying": underlying,
        "expiry": expiry,
        "spot": spot,
        "lot_size": lot_size,
        "n_strikes": int(df["strike"].nunique()),
    }

    # --- ATM straddle & expected move ---
    atm_rows = df[df["is_atm"]]
    if not atm_rows.empty:
        atm_strike = float(atm_rows["strike"].iloc[0])
        ce = atm_rows[atm_rows["option_type"] == "CE"]
        pe = atm_rows[atm_rows["option_type"] == "PE"]
        ce_px = float(ce["mid"].iloc[0]) if not ce.empty else np.nan
        pe_px = float(pe["mid"].iloc[0]) if not pe.empty else np.nan
        straddle = round(ce_px + pe_px, 2) if not (np.isnan(ce_px) or np.isnan(pe_px)) else None
        out["atm_strike"] = atm_strike
        out["atm_ce_price"] = round(ce_px, 2) if not np.isnan(ce_px) else None
        out["atm_pe_price"] = round(pe_px, 2) if not np.isnan(pe_px) else None
        out["atm_straddle"] = straddle
        if straddle and spot:
            out["expected_move_pct"] = round(straddle / spot * 100, 2)
            out["expected_move_abs"] = round(straddle, 2)
        # Synthetic forward via put-call parity: F ~= K + (C - P)
        if straddle is not None:
            out["synthetic_forward"] = round(atm_strike + (ce_px - pe_px), 2)

    # --- Put/Call ratios ---
    ce_oi = df.loc[df["option_type"] == "CE", "oi"].sum()
    pe_oi = df.loc[df["option_type"] == "PE", "oi"].sum()
    ce_vol = df.loc[df["option_type"] == "CE", "volume"].sum()
    pe_vol = df.loc[df["option_type"] == "PE", "volume"].sum()
    out["pcr_oi"] = round(pe_oi / ce_oi, 3) if ce_oi else None
    out["pcr_volume"] = round(pe_vol / ce_vol, 3) if ce_vol else None
    out["total_ce_oi"] = int(ce_oi)
    out["total_pe_oi"] = int(pe_oi)

    # --- Max OI strikes (support/resistance proxies) ---
    ce_by_strike = df[df["option_type"] == "CE"].set_index("strike")["oi"]
    pe_by_strike = df[df["option_type"] == "PE"].set_index("strike")["oi"]
    if not ce_by_strike.empty:
        out["max_ce_oi_strike"] = float(ce_by_strike.idxmax())   # resistance
    if not pe_by_strike.empty:
        out["max_pe_oi_strike"] = float(pe_by_strike.idxmax())   # support

    # --- Max pain ---
    out["max_pain"] = max_pain(df)

    # --- IV skew at +/- skew_dist_pct from spot ---
    out["iv_skew"] = _iv_skew(df, spot, skew_dist_pct)
    atm_iv = df.loc[df["is_atm"], "iv"]
    out["atm_iv"] = round(float(atm_iv.mean()), 3) if not atm_iv.empty else None

    return out


def _iv_skew(df: pd.DataFrame, spot: float, dist_pct: float) -> Optional[float]:
    """OTM put IV minus OTM call IV at ~`dist_pct` away from spot."""
    target_put = spot * (1 - dist_pct / 100.0)
    target_call = spot * (1 + dist_pct / 100.0)
    puts = df[(df["option_type"] == "PE") & (df["iv"] > 0)]
    calls = df[(df["option_type"] == "CE") & (df["iv"] > 0)]
    if puts.empty or calls.empty:
        return None
    put_iv = puts.iloc[(puts["strike"] - target_put).abs().argsort()[:1]]["iv"].iloc[0]
    call_iv = calls.iloc[(calls["strike"] - target_call).abs().argsort()[:1]]["iv"].iloc[0]
    return round(float(put_iv - call_iv), 3)
