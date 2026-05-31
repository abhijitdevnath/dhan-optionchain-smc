"""Parse the raw Dhan option-chain payload into a clean, enriched DataFrame.

Output is a *long* table: one row per (strike, option_type) with derived,
trade-relevant fields such as mid price, bid/ask spread, intrinsic/time value,
moneyness and premium-per-lot.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from .models import OptionQuote


def _nearest_strike(strikes, spot: float) -> Optional[float]:
    if not strikes:
        return None
    return min(strikes, key=lambda s: abs(s - spot))


def build_chain(
    raw: dict,
    *,
    underlying: str,
    segment: str,
    expiry: str,
    lot_size: int,
    snapshot_ts: Optional[datetime] = None,
) -> pd.DataFrame:
    """Convert a raw `data` payload from /optionchain into a long DataFrame.

    Parameters
    ----------
    raw : dict
        The `data` object: ``{"last_price": float, "oc": {strike: {ce, pe}}}``.
    underlying, segment, expiry : str
        Context metadata copied onto every row.
    lot_size : int
        Contract multiplier, used to compute premium-per-lot.
    """
    spot = float(raw.get("last_price") or 0.0)
    oc = raw.get("oc") or {}
    ts = (snapshot_ts or datetime.now(timezone.utc)).isoformat()

    strikes = []
    for k in oc.keys():
        try:
            strikes.append(float(k))
        except (TypeError, ValueError):
            continue
    atm_strike = _nearest_strike(strikes, spot)

    rows = []
    for strike_key, sides in oc.items():
        try:
            strike = float(strike_key)
        except (TypeError, ValueError):
            continue
        if not isinstance(sides, dict):
            continue
        for side_key, side_field in (("ce", "CE"), ("pe", "PE")):
            payload = sides.get(side_key)
            if not payload:
                continue
            q = OptionQuote.from_api(side_field, payload)
            rows.append(_row(q, strike, spot, lot_size, atm_strike,
                             underlying, segment, expiry, ts))

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.sort_values(["strike", "option_type"], inplace=True, ignore_index=True)
    return df


def _row(q: OptionQuote, strike: float, spot: float, lot_size: int,
         atm_strike: Optional[float], underlying: str, segment: str,
         expiry: str, ts: str) -> dict:
    bid, ask = q.top_bid_price, q.top_ask_price
    has_two_sided = bid > 0 and ask > 0
    mid = round((bid + ask) / 2.0, 4) if has_two_sided else q.last_price
    spread = round(ask - bid, 4) if has_two_sided else np.nan
    spread_pct = round(spread / mid * 100, 4) if (has_two_sided and mid > 0) else np.nan

    if q.option_type == "CE":
        intrinsic = max(spot - strike, 0.0)
        itm = spot > strike
    else:
        intrinsic = max(strike - spot, 0.0)
        itm = spot < strike
    ref_price = mid if mid and mid > 0 else q.last_price
    time_value = round(ref_price - intrinsic, 4) if ref_price else np.nan

    return {
        "underlying": underlying,
        "segment": segment,
        "expiry": expiry,
        "snapshot_ts": ts,
        "spot": spot,
        "strike": strike,
        "option_type": q.option_type,
        "is_atm": atm_strike is not None and strike == atm_strike,
        "moneyness": "ITM" if itm else ("ATM" if strike == atm_strike else "OTM"),
        "dist_from_spot": round(strike - spot, 2),
        "dist_pct": round((strike - spot) / spot * 100, 4) if spot else np.nan,
        "last_price": q.last_price,
        "average_price": q.average_price,
        "prev_close": q.previous_close_price,
        "bid": bid,
        "bid_qty": q.top_bid_quantity,
        "ask": ask,
        "ask_qty": q.top_ask_quantity,
        "mid": mid,
        "spread": spread,
        "spread_pct": spread_pct,
        "intrinsic": round(intrinsic, 4),
        "time_value": time_value,
        "iv": q.implied_volatility,
        "delta": q.delta,
        "gamma": q.gamma,
        "theta": q.theta,
        "vega": q.vega,
        "oi": q.oi,
        "prev_oi": q.previous_oi,
        "oi_change": q.oi - q.previous_oi,
        "oi_change_pct": round((q.oi - q.previous_oi) / q.previous_oi * 100, 2)
        if q.previous_oi else np.nan,
        "volume": q.volume,
        "lot_size": lot_size,
        "premium_per_lot": round(ref_price * lot_size, 2) if ref_price else np.nan,
        "security_id": q.security_id,
    }
