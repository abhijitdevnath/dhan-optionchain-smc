"""Signal generation: combine structure + ICT concepts into actionable setups.

The model is the classic ICT *pullback* entry, which is what gives a real edge:

  1. A liquidity sweep takes out resting stops (sell-side for longs).
  2. A change of character / displacement shifts structure in the new direction
     and leaves behind a fair-value gap (FVG) and/or an order block (OB).
  3. Price *retraces* into that FVG/OB zone -> we enter at the zone edge
     (proximal price), NOT at the extended close. This yields a tight,
     well-defined stop just beyond the zone and a large reward to the opposing
     liquidity -> high reward:risk.
  4. Optional gates: discount/premium location, killzone timing and
     higher-timeframe bias alignment.

Each present element adds to a confluence score; only setups above a score and a
minimum reward:risk are emitted. Evaluating candle `i` only uses information
confirmed on or before `i` (no look-ahead).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

import pandas as pd

from .concepts import (FVG, OrderBlock, detect_sweep, dealing_range,
                       find_fvgs, find_order_blocks, find_liquidity_pools,
                       premium_discount)
from .killzones import KillzoneConfig, active_killzone, in_killzone
from .structure import market_structure

Side = Literal["bull", "bear"]


@dataclass
class SignalConfig:
    swing_strength: int = 2
    sweep_lookback: int = 10         # candles before the shift to find a sweep
    displacement_lookback: int = 6   # candles around the shift to find FVG/OB
    setup_valid_bars: int = 12       # how long a pending setup stays armed
    range_lookback: int = 50         # dealing-range window
    min_rr: float = 2.0              # reject setups below this reward:risk
    min_confluence: float = 5.0      # reject setups below this score (max ~9)
    stop_buffer_frac: float = 0.0003  # buffer beyond the zone/swept extreme
    require_fvg: bool = True
    require_sweep: bool = False
    require_killzone: bool = True
    killzone: KillzoneConfig = field(default_factory=KillzoneConfig)
    fvg_min_gap_frac: float = 0.0
    ob_displacement_frac: float = 0.0008


@dataclass
class SmcSignal:
    index: int
    ts: object
    direction: Side                  # 'bull' -> buy CE, 'bear' -> buy PE
    entry: float
    stop: float
    target: float
    rr: float
    confluence: float
    grade: str
    reasons: List[str] = field(default_factory=list)
    spot: float = 0.0
    killzone: Optional[str] = None
    zone_top: float = 0.0
    zone_bottom: float = 0.0
    strategy: str = "pullback"        # which strategy produced this signal

    @property
    def risk(self) -> float:
        return abs(self.entry - self.stop)

    @property
    def reward(self) -> float:
        return abs(self.target - self.entry)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["ts"] = str(self.ts)
        return d


@dataclass
class _Setup:
    direction: Side
    event_index: int
    event_kind: str
    zone_top: float
    zone_bottom: float
    stop: float
    valid_until: int
    base_score: float
    reasons: List[str]
    has_fvg: bool
    has_ob: bool


def _grade(score: float) -> str:
    if score >= 7:
        return "A+"
    if score >= 5.5:
        return "A"
    if score >= 4:
        return "B"
    return "C"


class _Precomp:
    def __init__(self, df: pd.DataFrame, cfg: SignalConfig):
        self.fvgs = find_fvgs(df, cfg.fvg_min_gap_frac)
        self.obs = find_order_blocks(df, cfg.ob_displacement_frac)
        self.pools = find_liquidity_pools(df, cfg.swing_strength)
        self.structure = market_structure(df, cfg.swing_strength)


def _build_setups(df: pd.DataFrame, pre: _Precomp, cfg: SignalConfig) -> Dict[int, List[_Setup]]:
    """Create pending setups keyed by the event (structure-shift) candle index."""
    setups: Dict[int, List[_Setup]] = {}
    lows = df["low"].to_numpy()
    highs = df["high"].to_numpy()

    for event in pre.structure.events:
        direction = event.direction
        ei = event.index
        reasons: List[str] = []
        score = 0.0

        # sweep preceding the shift
        sweep = None
        for j in range(max(0, ei - cfg.sweep_lookback), ei + 1):
            s = detect_sweep(df, j, [p for p in pre.pools if p.index < j])
            if s and s.direction == direction:
                sweep = s
                break
        if sweep is not None:
            score += 2.0
            reasons.append(f"sweep@{sweep.level:.2f}")
        elif cfg.require_sweep:
            continue

        # structure
        if event.kind == "CHOCH":
            score += 2.0
            reasons.append("CHoCH")
        else:
            score += 1.0
            reasons.append("BOS")

        # entry zone: prefer the FVG from the displacement leg, else the OB
        lo_win = ei - cfg.displacement_lookback
        fvg = next((f for f in reversed(pre.fvgs)
                    if f.direction == direction and lo_win <= f.index <= ei + 1), None)
        ob = next((b for b in reversed(pre.obs)
                   if b.direction == direction and lo_win <= b.index <= ei + 1), None)

        zone_top = zone_bottom = None
        has_fvg = has_ob = False
        if fvg is not None:
            zone_top, zone_bottom = fvg.top, fvg.bottom
            has_fvg = True
            score += 1.0
            reasons.append(f"FVG[{fvg.bottom:.2f}-{fvg.top:.2f}]")
        if ob is not None:
            has_ob = True
            score += 1.0
            reasons.append("OB")
            if zone_top is None:
                zone_top, zone_bottom = ob.top, ob.bottom
            else:
                # tighten the zone to the overlap of FVG and OB when both exist
                zone_top = min(zone_top, ob.top) if direction == "bear" else max(zone_top, ob.top)
                zone_bottom = max(zone_bottom, ob.bottom) if direction == "bull" else min(zone_bottom, ob.bottom)

        if zone_top is None:
            if cfg.require_fvg:
                continue
            # fall back to a thin zone at the event close
            px = float(df["close"].iloc[ei])
            zone_top = zone_bottom = px

        # invalidation: beyond the swept extreme / zone
        buf = cfg.stop_buffer_frac * float(df["close"].iloc[ei])
        if direction == "bull":
            extreme = min(lows[max(0, ei - cfg.sweep_lookback):ei + 1].min(),
                          sweep.level if sweep else 1e18, zone_bottom)
            stop = float(extreme) - buf
        else:
            extreme = max(highs[max(0, ei - cfg.sweep_lookback):ei + 1].max(),
                          sweep.level if sweep else -1e18, zone_top)
            stop = float(extreme) + buf

        setups.setdefault(ei, []).append(_Setup(
            direction=direction, event_index=ei, event_kind=event.kind,
            zone_top=float(zone_top), zone_bottom=float(zone_bottom), stop=stop,
            valid_until=ei + cfg.setup_valid_bars, base_score=score,
            reasons=reasons, has_fvg=has_fvg, has_ob=has_ob,
        ))
    return setups


def _finalize(setup: _Setup, i: int, df: pd.DataFrame, pre: _Precomp,
              cfg: SignalConfig, htf_bias: Optional[Side]) -> Optional[SmcSignal]:
    """Given an armed setup tapped at candle i, build a signal if it qualifies."""
    row = df.iloc[i]
    ts = row["ts"]
    direction = setup.direction
    score = setup.base_score
    reasons = list(setup.reasons)

    # entry at the proximal edge of the zone
    entry = setup.zone_top if direction == "bull" else setup.zone_bottom
    stop = setup.stop

    # premium / discount location at entry
    rlow, rhigh = dealing_range(df, cfg.range_lookback, upto=i)
    pd_info = premium_discount(entry, rlow, rhigh)
    if direction == "bull" and pd_info["zone"] == "discount":
        score += 1.0
        reasons.append("discount")
    elif direction == "bear" and pd_info["zone"] == "premium":
        score += 1.0
        reasons.append("premium")

    # killzone
    kz = active_killzone(ts, cfg.killzone)
    if in_killzone(ts, cfg.killzone):
        if kz:
            score += 1.0
            reasons.append(f"kz:{kz}")
    elif cfg.require_killzone:
        return None

    # HTF bias
    if htf_bias is not None:
        if htf_bias == direction:
            score += 1.0
            reasons.append("HTF-aligned")
        else:
            return None

    # target: opposing resting liquidity beyond entry
    pools_known = [p for p in pre.pools if p.index <= i]
    if direction == "bull":
        bsl = [p.price for p in pools_known if p.side == "BSL" and p.price > entry]
        target = float(min(bsl)) if bsl else float(max(rhigh, entry + 3 * (entry - stop)))
    else:
        ssl = [p.price for p in pools_known if p.side == "SSL" and p.price < entry]
        target = float(max(ssl)) if ssl else float(min(rlow, entry - 3 * (stop - entry)))

    risk = abs(entry - stop)
    if risk <= 0:
        return None
    rr = abs(target - entry) / risk
    if rr < cfg.min_rr or score < cfg.min_confluence:
        return None

    return SmcSignal(
        index=i, ts=ts, direction=direction, entry=round(entry, 2),
        stop=round(stop, 2), target=round(target, 2), rr=round(rr, 2),
        confluence=round(score, 1), grade=_grade(score), reasons=reasons,
        spot=round(float(row["close"]), 2), killzone=kz,
        zone_top=round(setup.zone_top, 2), zone_bottom=round(setup.zone_bottom, 2),
    )


def _tapped(setup: _Setup, df: pd.DataFrame, i: int) -> bool:
    """Has candle i retraced into the setup's entry zone for the first time?"""
    lo = float(df["low"].iloc[i])
    hi = float(df["high"].iloc[i])
    if setup.direction == "bull":
        # price dips down into the gap (tags proximal edge) but stop not hit
        return lo <= setup.zone_top and lo > setup.stop
    else:
        return hi >= setup.zone_bottom and hi < setup.stop


def scan_signals(df: pd.DataFrame, cfg: Optional[SignalConfig] = None,
                 htf_bias: Optional[Side] = None) -> List[SmcSignal]:
    """Return every qualifying signal across the series (for backtesting)."""
    cfg = cfg or SignalConfig()
    if len(df) < cfg.swing_strength * 2 + 5:
        return []
    pre = _Precomp(df, cfg)
    setups_by_event = _build_setups(df, pre, cfg)

    # flatten and sort setups by event index; arm them as we walk forward
    all_setups = [s for lst in setups_by_event.values() for s in lst]
    all_setups.sort(key=lambda s: s.event_index)

    out: List[SmcSignal] = []
    consumed = set()
    for i in range(cfg.swing_strength + 2, len(df)):
        for k, setup in enumerate(all_setups):
            if k in consumed:
                continue
            if i <= setup.event_index or i > setup.valid_until:
                continue
            if _tapped(setup, df, i):
                sig = _finalize(setup, i, df, pre, cfg, htf_bias)
                consumed.add(k)  # consume on first tap regardless of qualify
                if sig is not None:
                    out.append(sig)
    out.sort(key=lambda s: s.index)
    return out


def generate_signal(df: pd.DataFrame, cfg: Optional[SignalConfig] = None,
                    htf_bias: Optional[Side] = None) -> Optional[SmcSignal]:
    """Return a signal if the *most recent* candle taps an armed setup (live use)."""
    cfg = cfg or SignalConfig()
    if len(df) < cfg.swing_strength * 2 + 5:
        return None
    pre = _Precomp(df, cfg)
    setups_by_event = _build_setups(df, pre, cfg)
    i = len(df) - 1
    candidates: List[SmcSignal] = []
    for lst in setups_by_event.values():
        for setup in lst:
            if setup.event_index < i <= setup.valid_until and _tapped(setup, df, i):
                sig = _finalize(setup, i, df, pre, cfg, htf_bias)
                if sig is not None:
                    candidates.append(sig)
    if not candidates:
        return None
    # prefer the highest-confluence, then highest-RR setup
    candidates.sort(key=lambda s: (s.confluence, s.rr), reverse=True)
    return candidates[0]
