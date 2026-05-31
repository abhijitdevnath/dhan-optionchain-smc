"""Market-structure detection: swing points, BOS, CHoCH and trend state.

Definitions (standard SMC):
  * Swing high/low: a fractal extreme with `strength` candles on each side.
  * BOS (Break of Structure): price closes beyond the most recent swing in the
    direction of the prevailing trend -> continuation.
  * CHoCH (Change of Character): the first structural break against the trend ->
    potential reversal. The earliest reliable reversal signal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Optional

import pandas as pd

Side = Literal["bull", "bear"]


@dataclass
class Swing:
    index: int
    price: float
    kind: Literal["high", "low"]
    ts: object = None


@dataclass
class StructureEvent:
    index: int          # candle index where the break confirmed
    kind: Literal["BOS", "CHOCH"]
    direction: Side     # 'bull' = upside break, 'bear' = downside break
    level: float        # the swing level that was broken
    ts: object = None


@dataclass
class StructureState:
    swings: List[Swing] = field(default_factory=list)
    events: List[StructureEvent] = field(default_factory=list)
    trend: Optional[Side] = None
    last_swing_high: Optional[Swing] = None
    last_swing_low: Optional[Swing] = None

    @property
    def last_event(self) -> Optional[StructureEvent]:
        return self.events[-1] if self.events else None


def find_swings(df: pd.DataFrame, strength: int = 2) -> List[Swing]:
    """Fractal swing detection. A swing high at i requires high[i] to be the max
    of the window [i-strength, i+strength] (strict on the left, >= on the right)."""
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    ts = df["ts"].to_numpy() if "ts" in df else [None] * len(df)
    n = len(df)
    swings: List[Swing] = []
    for i in range(strength, n - strength):
        wn = slice(i - strength, i + strength + 1)
        if highs[i] == max(highs[wn]) and highs[i] > max(highs[i - strength:i], default=-1e18):
            swings.append(Swing(i, float(highs[i]), "high", ts[i]))
        if lows[i] == min(lows[wn]) and lows[i] < min(lows[i - strength:i], default=1e18):
            swings.append(Swing(i, float(lows[i]), "low", ts[i]))
    swings.sort(key=lambda s: s.index)
    return swings


def market_structure(df: pd.DataFrame, strength: int = 2) -> StructureState:
    """Compute swing sequence and label BOS / CHoCH events, tracking trend.

    Uses candle *closes* to confirm breaks (avoids reacting to wicks, which are
    treated as liquidity sweeps elsewhere).
    """
    state = StructureState()
    swings = find_swings(df, strength)
    state.swings = swings
    if not swings:
        return state

    closes = df["close"].to_numpy()
    # Track the most recent confirmed swing high/low available *before* candle i.
    last_high: Optional[Swing] = None
    last_low: Optional[Swing] = None
    trend: Optional[Side] = None

    # Index swings by the candle at which they become "known" (index+strength).
    known_at = {}
    for s in swings:
        known_at.setdefault(s.index + strength, []).append(s)

    for i in range(len(df)):
        # register swings that have become confirmed by candle i
        for s in known_at.get(i, []):
            if s.kind == "high":
                last_high = s
            else:
                last_low = s

        c = closes[i]
        # upside break of last swing high
        if last_high is not None and c > last_high.price and i > last_high.index:
            direction: Side = "bull"
            kind = "BOS" if trend == "bull" else "CHOCH"
            if trend != "bull":
                state.events.append(StructureEvent(i, kind, direction, last_high.price,
                                                   df["ts"].iloc[i] if "ts" in df else None))
                trend = "bull"
            elif kind == "BOS":
                state.events.append(StructureEvent(i, kind, direction, last_high.price,
                                                   df["ts"].iloc[i] if "ts" in df else None))
            # consume the broken high so we don't refire on it
            last_high = None
        # downside break of last swing low
        if last_low is not None and c < last_low.price and i > last_low.index:
            direction = "bear"
            kind = "BOS" if trend == "bear" else "CHOCH"
            if trend != "bear":
                state.events.append(StructureEvent(i, kind, direction, last_low.price,
                                                   df["ts"].iloc[i] if "ts" in df else None))
                trend = "bear"
            elif kind == "BOS":
                state.events.append(StructureEvent(i, kind, direction, last_low.price,
                                                   df["ts"].iloc[i] if "ts" in df else None))
            last_low = None

    state.trend = trend
    # last known swings overall
    for s in swings:
        if s.kind == "high":
            state.last_swing_high = s
        else:
            state.last_swing_low = s
    return state
