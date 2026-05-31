"""Pluggable strategy framework for the SMC/ICT engine.

A *strategy* reads the lower-timeframe (LTF) candles plus a higher-timeframe
(HTF) context and emits :class:`SmcSignal` objects. This lets several models run
side by side and makes it easy to add new ones.

Implemented strategies:
  * ``pullback``     - sweep -> CHoCH/displacement -> FVG/OB retrace entry
                       (the original model; see :mod:`signals`).
  * ``turtle_soup``  - false breakout of a prior external high/low (PDH/PDL or
                       prior HTF candle extreme) that reverses; classic ICT
                       liquidity-grab reversal.
  * ``crt``          - Candle Range Theory: the prior HTF candle defines a range;
                       within the current HTF candle price sweeps one side of
                       that range and reclaims, then expands to the opposite
                       side / external liquidity. Built for the Indian session
                       where only ~6 hourly candles form: read the 1H range,
                       execute the reclaim on 1m/3m.

Workflow this enables (as requested): analyse the 1H timeframe for bias + range,
follow the HTF bias, and execute on 1m/3m; an internal-liquidity sweep upgrades
the setup and lets it target external liquidity for larger RR.

All scans are look-ahead-safe: evaluating candle ``i`` only uses HTF candles that
have fully closed at/before ``i`` and LTF information up to ``i``.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .concepts import (dealing_range, detect_sweep, find_liquidity_pools,
                       premium_discount)
from .killzones import active_killzone, in_killzone
from .signals import SignalConfig, SmcSignal, Side, _grade, scan_signals
from .structure import market_structure

IST = timedelta(hours=5, minutes=30)


# --------------------------------------------------------------------------
# Higher-timeframe + level context
# --------------------------------------------------------------------------
class StrategyContext:
    """Precomputed HTF bias, HTF range parents and prior-day external levels.

    `range_df` are the HTF candles (e.g. 1H). If not provided, callers may pass
    None and strategies that need a range will skip.
    """

    def __init__(self, df: pd.DataFrame, range_df: Optional[pd.DataFrame],
                 *, use_bias: bool = True, swing_strength: int = 2):
        self.df = df
        self._has_range = range_df is not None and not range_df.empty
        self.use_bias = use_bias and self._has_range
        self.range_df = range_df

        if self._has_range:
            self._r_ts = (pd.to_datetime(range_df["ts"], utc=True)
                          .astype("int64").to_numpy())  # epoch ns, UTC
            self._r_high = range_df["high"].to_numpy(dtype=float)
            self._r_low = range_df["low"].to_numpy(dtype=float)
            self._bias_by_idx = self._compute_bias(range_df, swing_strength)
        # prior-day external levels (computed on the LTF series)
        self._pd_high, self._pd_low = self._prior_day_levels(df)

    @staticmethod
    def _compute_bias(range_df: pd.DataFrame, strength: int) -> List[Optional[Side]]:
        st = market_structure(range_df, strength)
        bias: List[Optional[Side]] = [None] * len(range_df)
        events = sorted(st.events, key=lambda e: e.index)
        cur: Optional[Side] = None
        ei = 0
        for j in range(len(range_df)):
            while ei < len(events) and events[ei].index <= j:
                cur = events[ei].direction
                ei += 1
            bias[j] = cur
        return bias

    @staticmethod
    def _prior_day_levels(df: pd.DataFrame):
        if df.empty:
            return {}, {}
        ist = (pd.to_datetime(df["ts"], utc=True) + IST)
        dates = ist.dt.date
        day_high = df.groupby(dates)["high"].max()
        day_low = df.groupby(dates)["low"].min()
        ordered = list(day_high.index)
        pdh: Dict[object, float] = {}
        pdl: Dict[object, float] = {}
        for k, d in enumerate(ordered):
            if k == 0:
                continue
            prev = ordered[k - 1]
            pdh[d] = float(day_high.loc[prev])
            pdl[d] = float(day_low.loc[prev])
        self_high: Dict[object, float] = {}
        self_low: Dict[object, float] = {}
        for idx, dt in zip(df.index, dates):
            if dt in pdh:
                self_high[idx] = pdh[dt]
                self_low[idx] = pdl[dt]
        return self_high, self_low

    # -- lookups (look-ahead-safe) ----------------------------------------
    def _parent_idx(self, ts) -> int:
        """Index of the last *fully closed* HTF candle before the bucket of ts."""
        if not self._has_range:
            return -1
        q = pd.Timestamp(ts)
        q = q.tz_localize("UTC") if q.tzinfo is None else q.tz_convert("UTC")
        bucket = int(np.searchsorted(self._r_ts, q.value, side="right")) - 1
        return bucket - 1  # the candle before the currently-forming one

    def bias_at(self, ts) -> Optional[Side]:
        if not self.use_bias:
            return None
        k = self._parent_idx(ts)
        if k < 0 or k >= len(self._bias_by_idx):
            return None
        return self._bias_by_idx[k]

    def range_at(self, ts) -> Optional[Tuple[float, float]]:
        """(range_low, range_high) of the prior HTF candle for CRT."""
        k = self._parent_idx(ts)
        if k < 0:
            return None
        return float(self._r_low[k]), float(self._r_high[k])

    def prior_day(self, row_index) -> Optional[Tuple[float, float]]:
        if row_index in self._pd_low:
            return self._pd_low[row_index], self._pd_high[row_index]
        return None


# --------------------------------------------------------------------------
# Shared signal assembly (scoring + RR/killzone/bias gates)
# --------------------------------------------------------------------------
def _assemble(df: pd.DataFrame, i: int, direction: Side, entry: float,
              stop: float, target: float, base_score: float, reasons: List[str],
              cfg: SignalConfig, ctx: StrategyContext, name: str,
              zone: Optional[Tuple[float, float]] = None) -> Optional[SmcSignal]:
    ts = df["ts"].iloc[i]
    close = float(df["close"].iloc[i])
    score = base_score
    reasons = list(reasons)

    # premium / discount location
    rlow, rhigh = dealing_range(df, cfg.range_lookback, upto=i)
    pdz = premium_discount(entry, rlow, rhigh)
    if direction == "bull" and pdz["zone"] == "discount":
        score += 1.0
        reasons.append("discount")
    elif direction == "bear" and pdz["zone"] == "premium":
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

    # HTF bias alignment (never trade against it when enforced)
    bias = ctx.bias_at(ts)
    if bias is not None and ctx.use_bias:
        if bias == direction:
            score += 1.0
            reasons.append("HTF-aligned")
        else:
            return None

    risk = abs(entry - stop)
    if risk <= 0:
        return None
    rr = abs(target - entry) / risk
    if rr < cfg.min_rr or score < cfg.min_confluence:
        return None

    zt, zb = (zone if zone else (entry, entry))
    return SmcSignal(
        index=i, ts=ts, direction=direction, entry=round(entry, 2),
        stop=round(stop, 2), target=round(target, 2), rr=round(rr, 2),
        confluence=round(score, 1), grade=_grade(score), reasons=reasons,
        spot=round(close, 2), killzone=kz,
        zone_top=round(max(zt, zb), 2), zone_bottom=round(min(zt, zb), 2),
        strategy=name,
    )


# --------------------------------------------------------------------------
# Strategy base + implementations
# --------------------------------------------------------------------------
class Strategy:
    name = "base"

    def generate(self, df: pd.DataFrame, ctx: StrategyContext,
                 cfg: SignalConfig) -> List[SmcSignal]:
        raise NotImplementedError

    def evaluate_last(self, df: pd.DataFrame, ctx: StrategyContext,
                      cfg: SignalConfig) -> Optional[SmcSignal]:
        i = len(df) - 1
        sigs = [s for s in self.generate(df, ctx, cfg) if s.index == i]
        sigs.sort(key=lambda s: (s.confluence, s.rr), reverse=True)
        return sigs[0] if sigs else None


class PullbackStrategy(Strategy):
    """The original sweep -> CHoCH -> FVG/OB retrace model."""

    name = "pullback"

    def generate(self, df, ctx, cfg):
        out = []
        for s in scan_signals(df, cfg, htf_bias=None):
            if ctx.use_bias:
                bias = ctx.bias_at(s.ts)
                if bias is not None and bias != s.direction:
                    continue
                if bias == s.direction:
                    s.confluence += 1.0
                    s.grade = _grade(s.confluence)
                    s.reasons.append("HTF-aligned")
            s.strategy = "pullback"
            out.append(s)
        return out


class TurtleSoupStrategy(Strategy):
    """False-breakout reversal of a prior external high/low (liquidity grab).

    Bullish: price wicks below a prior-day low / prior HTF low (sell-side
    liquidity) but the candle closes back above it -> reversal long, targeting
    the opposite external liquidity. Bearish is the mirror.
    """

    name = "turtle_soup"

    def __init__(self, tol_frac: float = 0.0005, stop_buffer_frac: float = 0.0004):
        self.tol_frac = tol_frac
        self.stop_buffer_frac = stop_buffer_frac

    def generate(self, df, ctx, cfg):
        out: List[SmcSignal] = []
        if len(df) < 5:
            return out
        pools = find_liquidity_pools(df, cfg.swing_strength)
        highs = df["high"].to_numpy()
        lows = df["low"].to_numpy()
        closes = df["close"].to_numpy()

        for i in range(2, len(df)):
            ext_levels = self._external_levels(df, ctx, i)
            if not ext_levels:
                continue
            hi, lo, cl = float(highs[i]), float(lows[i]), float(closes[i])
            buf = self.stop_buffer_frac * cl

            # bullish: swept an SSL external level and reclaimed
            ssl = [lvl for (lvl, side, _) in ext_levels if side == "SSL"]
            done = False
            for level in ssl:
                tol = self.tol_frac * level
                if lo < level - tol and cl > level:
                    entry = cl
                    stop = lo - buf
                    target = self._opposite_target(ext_levels, "bull", entry, df, i)
                    if target is None:
                        continue
                    score = 3.0  # external sweep (2) + reclaim (1)
                    reasons = [f"turtle:swept SSL {level:.2f}", "reclaim"]
                    if self._internal_sweep(df, i, pools, "bull"):
                        score += 1.0
                        reasons.append("internal-sweep")
                    sig = _assemble(df, i, "bull", entry, stop, target, score,
                                    reasons, cfg, ctx, self.name)
                    if sig:
                        out.append(sig)
                        done = True
                        break
            if done:
                continue

            bsl = [lvl for (lvl, side, _) in ext_levels if side == "BSL"]
            for level in bsl:
                tol = self.tol_frac * level
                if hi > level + tol and cl < level:
                    entry = cl
                    stop = hi + buf
                    target = self._opposite_target(ext_levels, "bear", entry, df, i)
                    if target is None:
                        continue
                    score = 3.0
                    reasons = [f"turtle:swept BSL {level:.2f}", "reclaim"]
                    if self._internal_sweep(df, i, pools, "bear"):
                        score += 1.0
                        reasons.append("internal-sweep")
                    sig = _assemble(df, i, "bear", entry, stop, target, score,
                                    reasons, cfg, ctx, self.name)
                    if sig:
                        out.append(sig)
                        break
        return out

    def _external_levels(self, df, ctx: StrategyContext, i):
        levels = []
        pd_ = ctx.prior_day(df.index[i])
        if pd_:
            levels.append((pd_[0], "SSL", "PDL"))
            levels.append((pd_[1], "BSL", "PDH"))
        rng = ctx.range_at(df["ts"].iloc[i])
        if rng:
            levels.append((rng[0], "SSL", "HTF_low"))
            levels.append((rng[1], "BSL", "HTF_high"))
        return levels

    @staticmethod
    def _opposite_target(levels, direction, entry, df, i):
        if direction == "bull":
            ups = [lvl for (lvl, side, _) in levels if lvl > entry]
            if ups:
                return float(min(ups))
            _, rhigh = dealing_range(df, 50, upto=i)
            return float(rhigh) if rhigh > entry else None
        else:
            downs = [lvl for (lvl, side, _) in levels if lvl < entry]
            if downs:
                return float(max(downs))
            rlow, _ = dealing_range(df, 50, upto=i)
            return float(rlow) if rlow < entry else None

    @staticmethod
    def _internal_sweep(df, i, pools, direction) -> bool:
        s = detect_sweep(df, i, [p for p in pools if p.index < i])
        return s is not None and s.direction == direction


class CrtStrategy(Strategy):
    """Candle Range Theory: sweep + reclaim of the prior HTF candle's range.

    Bullish: within the current HTF candle, price trades below the prior HTF
    candle's low (manipulation) and an LTF candle reclaims above it -> long,
    targeting the prior HTF candle's high (range expansion) / external liquidity.
    """

    name = "crt"

    def __init__(self, tol_frac: float = 0.0003, stop_buffer_frac: float = 0.0004):
        self.tol_frac = tol_frac
        self.stop_buffer_frac = stop_buffer_frac

    def generate(self, df, ctx, cfg):
        out: List[SmcSignal] = []
        if not ctx._has_range or len(df) < 5:
            return out
        pools = find_liquidity_pools(df, cfg.swing_strength)
        highs = df["high"].to_numpy()
        lows = df["low"].to_numpy()
        closes = df["close"].to_numpy()

        cur_bucket = None
        swept_low = swept_high = False
        manip_low = manip_high = None  # extreme of the manipulation leg

        for i in range(len(df)):
            rng = ctx.range_at(df["ts"].iloc[i])
            bucket = ctx._parent_idx(df["ts"].iloc[i]) + 1  # current forming bucket id
            if bucket != cur_bucket:
                cur_bucket = bucket
                swept_low = swept_high = False
                manip_low = manip_high = None
            if rng is None:
                continue
            r_low, r_high = rng
            cl = float(closes[i])
            buf = self.stop_buffer_frac * cl

            # mark manipulation of either side and track its extreme
            if float(lows[i]) < r_low - self.tol_frac * r_low:
                swept_low = True
                manip_low = float(lows[i]) if manip_low is None else min(manip_low, float(lows[i]))
            if float(highs[i]) > r_high + self.tol_frac * r_high:
                swept_high = True
                manip_high = float(highs[i]) if manip_high is None else max(manip_high, float(highs[i]))

            # bullish reclaim of range low (first close back above after a sweep)
            if swept_low and cl > r_low:
                entry = cl
                stop = (manip_low if manip_low is not None else r_low) - buf
                target = float(r_high)
                if target > entry:
                    score = 3.0  # range sweep (2) + reclaim (1)
                    reasons = [f"CRT:swept range low {r_low:.2f}",
                               f"reclaim->{r_high:.2f}"]
                    if CrtStrategy._internal(df, i, pools, "bull"):
                        score += 1.0
                        reasons.append("internal-sweep")
                    sig = _assemble(df, i, "bull", entry, stop, target, score,
                                    reasons, cfg, ctx, self.name,
                                    zone=(r_low, entry))
                    if sig:
                        out.append(sig)
                # one evaluation per sweep: disarm (re-arms on a fresh sweep)
                swept_low = False
                manip_low = None

            # bearish reclaim of range high (first close back below after a sweep)
            if swept_high and cl < r_high:
                entry = cl
                stop = (manip_high if manip_high is not None else r_high) + buf
                target = float(r_low)
                if target < entry:
                    score = 3.0
                    reasons = [f"CRT:swept range high {r_high:.2f}",
                               f"reclaim->{r_low:.2f}"]
                    if CrtStrategy._internal(df, i, pools, "bear"):
                        score += 1.0
                        reasons.append("internal-sweep")
                    sig = _assemble(df, i, "bear", entry, stop, target, score,
                                    reasons, cfg, ctx, self.name,
                                    zone=(entry, r_high))
                    if sig:
                        out.append(sig)
                swept_high = False
                manip_high = None
        return out

    @staticmethod
    def _internal(df, i, pools, direction) -> bool:
        s = detect_sweep(df, i, [p for p in pools if p.index < i])
        return s is not None and s.direction == direction


# --------------------------------------------------------------------------
# Registry + combined scanners
# --------------------------------------------------------------------------
STRATEGY_REGISTRY: Dict[str, type] = {
    "pullback": PullbackStrategy,
    "turtle_soup": TurtleSoupStrategy,
    "crt": CrtStrategy,
}


def build_strategies(names) -> List[Strategy]:
    """Instantiate strategies from names. Accepts a list of names or 'all'."""
    if names is None:
        names = ["pullback"]
    if isinstance(names, str):
        names = list(STRATEGY_REGISTRY) if names == "all" \
            else [n.strip() for n in names.split(",")]
    out = []
    for n in names:
        if isinstance(n, Strategy):
            out.append(n)
            continue
        if n not in STRATEGY_REGISTRY:
            raise KeyError(f"Unknown strategy '{n}'. Known: {', '.join(STRATEGY_REGISTRY)}")
        out.append(STRATEGY_REGISTRY[n]())
    return out


def scan_strategies(df: pd.DataFrame, cfg: SignalConfig, strategies,
                    *, htf_df: Optional[pd.DataFrame] = None,
                    use_bias: Optional[bool] = None) -> List[SmcSignal]:
    """Run several strategies and return all signals sorted by candle index."""
    strats = build_strategies(strategies)
    if use_bias is None:
        use_bias = htf_df is not None
    ctx = StrategyContext(df, htf_df, use_bias=use_bias, swing_strength=cfg.swing_strength)
    out: List[SmcSignal] = []
    for strat in strats:
        out.extend(strat.generate(df, ctx, cfg))
    # best-first within a candle so the backtest takes the strongest setup
    out.sort(key=lambda s: (s.index, -s.confluence, -s.rr))
    return out


def generate_latest(df: pd.DataFrame, cfg: SignalConfig, strategies,
                    *, htf_df: Optional[pd.DataFrame] = None,
                    use_bias: Optional[bool] = None) -> Optional[SmcSignal]:
    """Return the best signal whose entry is the most recent candle (live use)."""
    i = len(df) - 1
    sigs = [s for s in scan_strategies(df, cfg, strategies, htf_df=htf_df, use_bias=use_bias)
            if s.index == i]
    sigs.sort(key=lambda s: (s.confluence, s.rr), reverse=True)
    return sigs[0] if sigs else None
