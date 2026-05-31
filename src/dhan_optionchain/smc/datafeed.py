"""Historical candle feeds for backtesting / walk-forward.

Two sources:
  * Dhan intraday (real, requires credentials) - chunked into <=90-day windows
    because the endpoint returns at most 90 days of minute data per request.
  * Yahoo Finance (real, public, no credentials) - convenient for validating the
    model on actual NIFTY (^NSEI) / Bank Nifty (^NSEBANK) / Sensex (^BSESN)
    price action right now. Data source: Yahoo Finance chart API.

Both return the standard candle DataFrame (ts, open, high, low, close, volume).
Fetched results are cached under ``<cache_dir>/candles/`` so repeated backtests
don't re-hit the network.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd

from ..client import DhanClient
from .candles import CANDLE_COLUMNS, CandleSource, to_frame

MAX_DAYS_PER_REQUEST = 90

# Yahoo symbols for the major Indian indices (underlyings, not options).
YAHOO_SYMBOLS = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
    "MIDCPNIFTY": "^NSEMDCP50",
    "SENSEX": "^BSESN",
    "NIFTYNXT50": "^NSMIDCP",
}


def _cache_file(cache_dir: str, tag: str, interval: str) -> str:
    d = os.path.join(cache_dir, "candles")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{tag}_{interval}.parquet")


# --------------------------------------------------------------------------
# Dhan (real, credentialed)
# --------------------------------------------------------------------------
def fetch_intraday_range(
    client: DhanClient,
    source: CandleSource,
    *,
    interval: str = "1",
    from_dt: datetime,
    to_dt: datetime,
    chunk_days: int = 80,
    cache_dir: Optional[str] = ".cache",
    use_cache: bool = True,
) -> pd.DataFrame:
    """Assemble a long Dhan intraday history by chunking into <=90-day windows."""
    chunk_days = min(chunk_days, MAX_DAYS_PER_REQUEST)
    tag = f"dhan_{source.security_id}_{source.exchange_segment}"
    cache_path = _cache_file(cache_dir, tag, f"{interval}m") if cache_dir else None

    frames = []
    if use_cache and cache_path and os.path.exists(cache_path):
        try:
            frames.append(pd.read_parquet(cache_path))
        except Exception:
            pass

    cursor = from_dt
    while cursor < to_dt:
        window_end = min(cursor + timedelta(days=chunk_days), to_dt)
        body = {
            "securityId": str(source.security_id),
            "exchangeSegment": source.exchange_segment,
            "instrument": source.instrument,
            "interval": str(interval),
            "oi": False,
            "fromDate": cursor.strftime("%Y-%m-%d %H:%M:%S"),
            "toDate": window_end.strftime("%Y-%m-%d %H:%M:%S"),
        }
        payload = client._post("/charts/intraday", body)
        frames.append(to_frame(payload))
        cursor = window_end

    return _finalise(frames, cache_path)


# --------------------------------------------------------------------------
# Yahoo Finance (real, public, no credentials)
# --------------------------------------------------------------------------
def fetch_yahoo(
    symbol: str,
    *,
    interval: str = "15m",
    range_: str = "60d",
    cache_dir: Optional[str] = ".cache",
    use_cache: bool = True,
    timeout: float = 30.0,
) -> pd.DataFrame:
    """Fetch real index candles from Yahoo Finance.

    `symbol` may be a registry key (e.g. "NIFTY") or a raw Yahoo symbol
    (e.g. "^NSEI"). Intraday availability: 1m ~7d, 5m/15m ~60d, 60m ~730d.
    Returns the standard candle DataFrame in UTC.
    """
    ysym = YAHOO_SYMBOLS.get(symbol.strip().upper(), symbol)
    tag = f"yahoo_{ysym.replace('^', '').replace('.', '_')}_{range_}"
    cache_path = _cache_file(cache_dir, tag, interval) if cache_dir else None
    if use_cache and cache_path and os.path.exists(cache_path):
        try:
            return pd.read_parquet(cache_path)
        except Exception:
            pass

    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{urllib.parse.quote(ysym)}?interval={interval}&range={range_}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    result = data["chart"]["result"][0]
    ts = result.get("timestamp") or []
    q = result["indicators"]["quote"][0]
    df = pd.DataFrame(
        {
            "ts": [datetime.fromtimestamp(int(t), tz=timezone.utc) for t in ts],
            "open": q.get("open") or [],
            "high": q.get("high") or [],
            "low": q.get("low") or [],
            "close": q.get("close") or [],
            "volume": q.get("volume") or [0] * len(ts),
        }
    )
    # Yahoo emits nulls for gaps; drop incomplete candles.
    df.dropna(subset=["open", "high", "low", "close"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return _finalise([df], cache_path)


def _finalise(frames, cache_path: Optional[str]) -> pd.DataFrame:
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame(columns=CANDLE_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df.drop_duplicates(subset=["ts"], inplace=True)
    df.sort_values("ts", inplace=True, ignore_index=True)
    if cache_path:
        try:
            df.to_parquet(cache_path, index=False)
        except Exception:
            pass
    return df
