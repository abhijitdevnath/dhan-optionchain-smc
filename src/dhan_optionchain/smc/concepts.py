"""ICT concept detectors: FVG, order blocks, liquidity, premium/discount, OTE.

All functions operate on the candle DataFrame (columns: ts, open, high, low,
close, volume) and return lightweight dataclasses / dicts. Index `i` refers to
the positional row in the DataFrame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple

import pandas as pd

Side = Literal["bull", "bear"]


@dataclass
class FVG:
    index: int          # index of the 3rd candle forming the gap
    direction: Side
    top: float
    bottom: float
    mitigated: bool = False

    @property
    def mid(self) -> float:
        return (self.top + self.bottom) / 2.0


@dataclass
class OrderBlock:
    index: int
    direction: Side     # 'bull' OB = demand (buy), 'bear' OB = supply (sell)
    top: float
    bottom: float
    mitigated: bool = False

    @property
    def mid(self) -> float:
        return (self.top + self.bottom) / 2.0


@dataclass
class LiquidityPool:
    index: int
    price: float
    side: Literal["BSL", "SSL"]   # buy-side (above) / sell-side (below) liquidity
    equal: bool = False           # part of an equal-highs/lows cluster


def find_fvgs(df: pd.DataFrame, min_gap_frac: float = 0.0) -> List[FVG]:
    """Detect 3-candle fair value gaps (imbalances).

    Bullish FVG: low[i] > high[i-2]  -> gap (high[i-2], low[i])
    Bearish FVG: high[i] < low[i-2]  -> gap (high[i], low[i-2])
    `min_gap_frac` filters tiny gaps relative to price.
    """
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    out: List[FVG] = []
    for i in range(2, len(df)):
        ref = (highs[i] + lows[i]) / 2.0
        if lows[i] > highs[i - 2]:
            gap = lows[i] - highs[i - 2]
            if gap >= min_gap_frac * ref:
                out.append(FVG(i, "bull", top=float(lows[i]), bottom=float(highs[i - 2])))
        elif highs[i] < lows[i - 2]:
            gap = lows[i - 2] - highs[i]
            if gap >= min_gap_frac * ref:
                out.append(FVG(i, "bear", top=float(lows[i - 2]), bottom=float(highs[i])))
    return out


def mark_mitigated_fvgs(fvgs: List[FVG], df: pd.DataFrame) -> List[FVG]:
    """Flag FVGs that price has since traded back into (filled)."""
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    for f in fvgs:
        after_low = lows[f.index + 1:]
        after_high = highs[f.index + 1:]
        if len(after_low) == 0:
            continue
        if f.direction == "bull":
            f.mitigated = bool((after_low <= f.top).any())
        else:
            f.mitigated = bool((after_high >= f.bottom).any())
    return fvgs


def find_order_blocks(df: pd.DataFrame, displacement_frac: float = 0.0008) -> List[OrderBlock]:
    """Order block = last opposing candle before a displacement move.

    Bullish OB: last down-close candle immediately before a strong up candle.
    Bearish OB: last up-close candle immediately before a strong down candle.
    """
    o = df["open"].to_numpy()
    c = df["close"].to_numpy()
    h = df["high"].to_numpy()
    low = df["low"].to_numpy()
    out: List[OrderBlock] = []
    for i in range(1, len(df)):
        move = c[i] - o[i]
        ref = c[i] if c[i] else 1.0
        strong = abs(move) >= displacement_frac * ref
        if not strong:
            continue
        if move > 0 and c[i - 1] < o[i - 1]:       # up displacement after down candle
            out.append(OrderBlock(i - 1, "bull", top=float(h[i - 1]), bottom=float(low[i - 1])))
        elif move < 0 and c[i - 1] > o[i - 1]:     # down displacement after up candle
            out.append(OrderBlock(i - 1, "bear", top=float(h[i - 1]), bottom=float(low[i - 1])))
    return out


def find_liquidity_pools(df: pd.DataFrame, strength: int = 2,
                         equal_tol_frac: float = 0.0005) -> List[LiquidityPool]:
    """Resting liquidity at prior swing highs (BSL) and lows (SSL).

    Swing highs cluster buy-stops above (BSL); swing lows cluster sell-stops
    below (SSL). Near-equal extremes are flagged as `equal` (stronger draw).
    """
    from .structure import find_swings

    swings = find_swings(df, strength)
    pools: List[LiquidityPool] = []
    highs = [s for s in swings if s.kind == "high"]
    lows = [s for s in swings if s.kind == "low"]
    for s in highs:
        pools.append(LiquidityPool(s.index, s.price, "BSL"))
    for s in lows:
        pools.append(LiquidityPool(s.index, s.price, "SSL"))
    # flag equal highs / equal lows
    for group in (highs, lows):
        for a in range(len(group)):
            for b in range(a + 1, len(group)):
                pa, pb = group[a].price, group[b].price
                if abs(pa - pb) <= equal_tol_frac * max(pa, pb):
                    for p in pools:
                        if p.index in (group[a].index, group[b].index):
                            p.equal = True
    return pools


@dataclass
class Sweep:
    index: int
    direction: Side     # 'bull' = sell-side swept then reversed up
    level: float


def detect_sweep(df: pd.DataFrame, i: int, pools: List[LiquidityPool],
                 tol_frac: float = 0.0) -> Optional[Sweep]:
    """Did candle `i` sweep resting liquidity and close back inside?

    Sell-side sweep (bullish): low pierces an SSL level but close stays above it.
    Buy-side sweep (bearish): high pierces a BSL level but close stays below it.
    """
    if i >= len(df):
        return None
    row = df.iloc[i]
    hi, lo, cl = float(row["high"]), float(row["low"]), float(row["close"])
    best: Optional[Sweep] = None
    for p in pools:
        if p.index >= i:
            continue
        tol = tol_frac * p.price
        if p.side == "SSL" and lo < p.price - tol and cl > p.price:
            cand = Sweep(i, "bull", p.price)
            if best is None or (p.price > best.level):
                best = cand
        if p.side == "BSL" and hi > p.price + tol and cl < p.price:
            cand = Sweep(i, "bear", p.price)
            if best is None or (p.price < best.level):
                best = cand
    return best


def dealing_range(df: pd.DataFrame, lookback: int = 50,
                  upto: Optional[int] = None) -> Tuple[float, float]:
    """Return (range_low, range_high) over the recent window up to `upto`."""
    end = len(df) if upto is None else min(upto + 1, len(df))
    start = max(0, end - lookback)
    window = df.iloc[start:end]
    return float(window["low"].min()), float(window["high"].max())


def premium_discount(price: float, rng_low: float, rng_high: float) -> dict:
    """Classify price within a dealing range (equilibrium = 50%).

    Returns zone label, equilibrium, and the OTE band (62%-79% retracement),
    which ICT favours for entries.
    """
    if rng_high <= rng_low:
        return {"zone": "n/a", "equilibrium": price, "pct": 0.5}
    eq = (rng_high + rng_low) / 2.0
    pct = (price - rng_low) / (rng_high - rng_low)
    zone = "discount" if pct < 0.5 else ("premium" if pct > 0.5 else "equilibrium")
    # OTE for longs: 62-79% retracement *down* from the high => price band
    ote_long = (rng_high - 0.79 * (rng_high - rng_low), rng_high - 0.62 * (rng_high - rng_low))
    ote_short = (rng_low + 0.62 * (rng_high - rng_low), rng_low + 0.79 * (rng_high - rng_low))
    return {
        "zone": zone,
        "equilibrium": eq,
        "pct": round(pct, 4),
        "ote_long": ote_long,
        "ote_short": ote_short,
        "range_low": rng_low,
        "range_high": rng_high,
    }
