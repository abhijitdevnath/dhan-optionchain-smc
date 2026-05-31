"""Intraday OHLC candle source for the SMC engine.

Live data comes from Dhan's intraday endpoint:
    POST /v2/charts/intraday
    body: securityId, exchangeSegment, instrument, interval(1/5/15/25/60),
          oi, fromDate, toDate ("YYYY-MM-DD HH:MM:SS")
    response: parallel arrays open/high/low/close/volume/timestamp[/open_interest]

A synthetic generator is also provided so the whole engine + backtest can run
offline. It produces a regime-switching random walk and deliberately injects
liquidity sweeps followed by displacement (so SMC setups actually occur).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import pandas as pd

from ..client import DhanClient

# Index underlyings trade on the IDX_I segment with instrument type INDEX.
DEFAULT_INSTRUMENT = "INDEX"

CANDLE_COLUMNS = ["ts", "open", "high", "low", "close", "volume"]


@dataclass
class CandleSource:
    """Identifies which instrument's candles to pull."""

    security_id: int
    exchange_segment: str = "IDX_I"
    instrument: str = DEFAULT_INSTRUMENT


def to_frame(payload: dict) -> pd.DataFrame:
    """Convert Dhan's parallel-array OHLC payload into a tidy DataFrame."""
    if not payload:
        return pd.DataFrame(columns=CANDLE_COLUMNS)
    ts = payload.get("timestamp") or []
    df = pd.DataFrame(
        {
            "ts": [datetime.fromtimestamp(int(t), tz=timezone.utc) for t in ts],
            "open": payload.get("open") or [],
            "high": payload.get("high") or [],
            "low": payload.get("low") or [],
            "close": payload.get("close") or [],
            "volume": payload.get("volume") or [0] * len(ts),
        }
    )
    if df.empty:
        return df
    df.sort_values("ts", inplace=True, ignore_index=True)
    return df


def fetch_intraday(
    client: DhanClient,
    source: CandleSource,
    *,
    interval: str = "1",
    from_dt: Optional[datetime] = None,
    to_dt: Optional[datetime] = None,
    lookback_minutes: int = 600,
) -> pd.DataFrame:
    """Fetch intraday candles for an instrument and return a DataFrame.

    Reuses the authenticated DhanClient (and its rate limiter). `interval` is one
    of "1", "5", "15", "25", "60".
    """
    to_dt = to_dt or datetime.now()
    from_dt = from_dt or (to_dt - timedelta(minutes=lookback_minutes))
    body = {
        "securityId": str(source.security_id),
        "exchangeSegment": source.exchange_segment,
        "instrument": source.instrument,
        "interval": str(interval),
        "oi": False,
        "fromDate": from_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "toDate": to_dt.strftime("%Y-%m-%d %H:%M:%S"),
    }
    # `_post` handles auth headers, retries and rate limiting.
    payload = client._post("/charts/intraday", body)
    return to_frame(payload)


def generate_mock_candles(
    n: int = 375,
    start_price: float = 25650.0,
    interval_minutes: int = 1,
    seed: Optional[int] = 7,
    start_ts: Optional[datetime] = None,
    tick: float = 0.05,
) -> pd.DataFrame:
    """Generate synthetic 1-min index candles with embedded SMC structure.

    The series alternates between trend and consolidation regimes and, at random
    points, performs a *stop hunt*: a spike beyond a recent extreme that snaps
    back (liquidity sweep) and then displaces in the opposite direction. This
    yields realistic order blocks, fair value gaps and CHoCH events.
    """
    rng = random.Random(seed)
    # Default the clock so candles fall in NSE hours when converted to IST
    # (UTC 03:45 == 09:15 IST), which makes killzone logic meaningful in mock.
    start_ts = start_ts or datetime(2024, 10, 31, 3, 45, tzinfo=timezone.utc)

    price = start_price
    base_vol = start_price * 0.0006  # ~6 bps per-minute baseline move
    regime_left = 0
    drift = 0.0
    rows = []
    recent_highs: List[float] = []
    recent_lows: List[float] = []

    i = 0
    while i < n:
        if regime_left <= 0:
            # switch regime: 0=range, +1=uptrend, -1=downtrend
            r = rng.random()
            regime = 0 if r < 0.4 else (1 if r < 0.7 else -1)
            drift = regime * base_vol * rng.uniform(0.4, 0.9)
            regime_left = rng.randint(10, 30)

        o = price
        # Occasionally inject a stop-hunt / sweep + displacement.
        do_sweep = (
            rng.random() < 0.06
            and len(recent_highs) > 5
        )
        if do_sweep:
            sweep_up = rng.random() < 0.5
            if sweep_up:
                level = max(recent_highs[-5:])
                hi = level + base_vol * rng.uniform(1.5, 3.0)
                c = o - base_vol * rng.uniform(0.5, 1.5)   # close back below -> bearish
                lo = min(o, c) - base_vol * rng.uniform(0.1, 0.5)
                drift = -base_vol * rng.uniform(0.6, 1.2)
            else:
                level = min(recent_lows[-5:])
                lo = level - base_vol * rng.uniform(1.5, 3.0)
                c = o + base_vol * rng.uniform(0.5, 1.5)   # close back above -> bullish
                hi = max(o, c) + base_vol * rng.uniform(0.1, 0.5)
                drift = base_vol * rng.uniform(0.6, 1.2)
            regime_left = rng.randint(6, 14)
        else:
            shock = rng.gauss(drift, base_vol)
            c = o + shock
            wick = base_vol * rng.uniform(0.2, 1.2)
            hi = max(o, c) + wick * rng.uniform(0.2, 1.0)
            lo = min(o, c) - wick * rng.uniform(0.2, 1.0)

        # round to tick
        o = round(o / tick) * tick
        c = round(c / tick) * tick
        hi = round(max(hi, o, c) / tick) * tick
        lo = round(min(lo, o, c) / tick) * tick

        vol = int(max(0, rng.gauss(120000, 40000)))
        rows.append(
            {
                "ts": start_ts + timedelta(minutes=i * interval_minutes),
                "open": round(o, 2),
                "high": round(hi, 2),
                "low": round(lo, 2),
                "close": round(c, 2),
                "volume": vol,
            }
        )
        recent_highs.append(hi)
        recent_lows.append(lo)
        price = c
        regime_left -= 1
        i += 1

    return pd.DataFrame(rows, columns=CANDLE_COLUMNS)


def generate_mock_sessions(
    n_sessions: int = 40,
    candles_per_session: int = 375,
    start_price: float = 25650.0,
    interval_minutes: int = 1,
    seed: Optional[int] = 7,
) -> List[pd.DataFrame]:
    """Return a list of independent synthetic sessions (for aggregate backtests).

    Each session is generated with a distinct seed and its own NSE clock, so
    killzone logic and per-session structure remain realistic. Returning a list
    (rather than one concatenated frame) avoids spurious overnight-gap FVGs.
    """
    base = seed if seed is not None else 0
    out: List[pd.DataFrame] = []
    price = start_price
    for k in range(n_sessions):
        df = generate_mock_candles(
            n=candles_per_session, start_price=price,
            interval_minutes=interval_minutes,
            seed=(base + k) if seed is not None else None,
            start_ts=datetime(2024, 10, 31, 3, 45, tzinfo=timezone.utc)
            + timedelta(days=k),
        )
        if not df.empty:
            price = float(df["close"].iloc[-1])  # carry close to next session
        out.append(df)
    return out



def resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample a candle DataFrame to a higher timeframe (e.g. '60min').

    Used by Candle Range Theory to derive the higher-timeframe "range" candles
    when a dedicated HTF feed is not supplied. Returns the standard schema.
    """
    if df.empty:
        return df.copy()
    s = df.set_index("ts")
    agg = pd.DataFrame(
        {
            "open": s["open"].resample(rule).first(),
            "high": s["high"].resample(rule).max(),
            "low": s["low"].resample(rule).min(),
            "close": s["close"].resample(rule).last(),
            "volume": s["volume"].resample(rule).sum(),
        }
    ).dropna(subset=["open", "high", "low", "close"]).reset_index()
    return agg[CANDLE_COLUMNS]
