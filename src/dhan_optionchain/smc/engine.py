"""Scalp engine: turn an SMC signal on the index into an option trade plan.

A directional signal on the underlying is mapped to a concrete, *liquid* option
strike (CE for bullish, PE for bearish). Underlying stop/target distances are
converted to option-premium terms via the strike's delta, and a hard premium
stop caps per-trade risk. Tradability scoring (from the base package) ensures we
only scalp strikes that can actually be entered and exited cleanly.
"""

from __future__ import annotations

import time as _time
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

import pandas as pd

from ..config import Settings, get_underlying
from ..pipeline import generate_option_premium
from ..tradability import TradabilityConfig
from .candles import (CandleSource, fetch_intraday, generate_mock_candles)
from .signals import SignalConfig, SmcSignal, generate_signal
from .structure import market_structure


@dataclass
class EngineConfig:
    underlying: str = "NIFTY"
    interval: str = "3"               # entry timeframe (minutes) - execute on 1m/3m
    htf_interval: str = "60"          # higher timeframe for bias + CRT range (1H)
    range_interval: str = "60"        # HTF used as the CRT "range" candle
    use_htf_bias: bool = True
    strategies: List[str] = field(default_factory=lambda: ["pullback"])
    target_delta: float = 0.5         # pick strike whose |delta| is nearest this
    max_premium_sl_pct: float = 35.0  # hard cap on premium risk per trade
    tp1_r: float = 0.75               # first partial target, in units of risk
    tp1_size: float = 0.5             # fraction taken off at TP1
    move_to_be: bool = True           # move stop to breakeven after TP1
    lots: int = 1
    signal: SignalConfig = field(default_factory=SignalConfig)
    tradability: TradabilityConfig = field(
        default_factory=lambda: TradabilityConfig(
            min_oi=50_000, min_volume=50_000, max_spread_pct=2.5, max_dist_pct=6.0
        )
    )


@dataclass
class TradePlan:
    signal: SmcSignal
    option_type: str                  # "CE" / "PE"
    strike: float
    security_id: Optional[int]
    delta: float
    option_entry: float
    option_stop: float
    option_target: float
    option_tp1: float
    option_rr: float
    premium_risk_pct: float
    lot_size: int
    lots: int
    quality_score: float
    liquidity_tier: str
    expiry: str
    tp1_size: float = 0.5
    move_to_be: bool = True

    @property
    def capital_at_risk(self) -> float:
        return round((self.option_entry - self.option_stop) * self.lot_size * self.lots, 2)

    @property
    def summary(self) -> str:
        s = self.signal
        be = " ->BE" if self.move_to_be else ""
        return (
            f"[{s.grade}] {self.option_type} {self.strike:g} {self.expiry}  "
            f"dir={s.direction}  entry~{self.option_entry}  SL={self.option_stop}  "
            f"TP1({int(self.tp1_size*100)}%)={self.option_tp1}{be}  TP2={self.option_target}  "
            f"optRR={self.option_rr}  (underlying RR={s.rr}, conf={s.confluence})\n"
            f"    spot={s.spot} idx entry/SL/TP={s.entry}/{s.stop}/{s.target}  "
            f"zone=[{s.zone_bottom}-{s.zone_top}]  "
            f"riskPremium={self.premium_risk_pct}%  capRisk={self.capital_at_risk} "
            f"x{self.lots}lot  liq={self.liquidity_tier}({self.quality_score})\n"
            f"    why: {', '.join(s.reasons)}"
        )


class ScalpEngine:
    """Coordinates candle data, signal generation and option mapping."""

    def __init__(self, cfg: Optional[EngineConfig] = None,
                 settings: Optional[Settings] = None, mock: bool = False):
        self.cfg = cfg or EngineConfig()
        self.settings = settings or Settings.from_env()
        self.mock = mock
        self._client = None
        self._u = get_underlying(self.cfg.underlying)

    # -- data --------------------------------------------------------------
    def _client_lazy(self):
        if self._client is None:
            from ..client import DhanClient
            self._client = DhanClient(self.settings)
        return self._client

    def candles(self, interval: str, lookback_minutes: int = 600,
                mock_n: int = 375) -> pd.DataFrame:
        if self.mock:
            step = int(interval) if str(interval).isdigit() else 1
            return generate_mock_candles(n=mock_n, interval_minutes=step,
                                         start_price=25650.0, seed=None)
        src = CandleSource(self._u.security_id, self._u.underlying_seg, "INDEX")
        return fetch_intraday(self._client_lazy(), src, interval=interval,
                              lookback_minutes=lookback_minutes)

    def htf_bias(self, htf_df: Optional[pd.DataFrame] = None):
        if not self.cfg.use_htf_bias:
            return None
        df = htf_df if htf_df is not None else self.candles(self.cfg.htf_interval)
        return market_structure(df, self.cfg.signal.swing_strength).trend

    # -- decision ----------------------------------------------------------
    def range_candles(self, entry_df: Optional[pd.DataFrame] = None) -> Optional[pd.DataFrame]:
        """HTF candles used for bias + CRT range. Resampled in mock mode."""
        need = self.cfg.use_htf_bias or "crt" in self.cfg.strategies \
            or "turtle_soup" in self.cfg.strategies
        if not need:
            return None
        if self.mock:
            from .candles import resample_ohlc
            if entry_df is None or entry_df.empty:
                return None
            return resample_ohlc(entry_df, f"{int(self.cfg.range_interval)}min")
        return self.candles(self.cfg.htf_interval, lookback_minutes=80 * 375)

    def decide(self, df: Optional[pd.DataFrame] = None,
               htf_df: Optional[pd.DataFrame] = None) -> Optional[TradePlan]:
        """Produce a trade plan if the latest candle completes a valid setup."""
        from .strategies import generate_latest
        df = df if df is not None else self.candles(self.cfg.interval)
        range_df = htf_df if htf_df is not None else self.range_candles(df)
        sig = generate_latest(df, self.cfg.signal, self.cfg.strategies,
                              htf_df=range_df, use_bias=self.cfg.use_htf_bias)
        if sig is None:
            return None
        return self.map_to_option(sig)

    def map_to_option(self, sig: SmcSignal) -> Optional[TradePlan]:
        side = "CE" if sig.direction == "bull" else "PE"
        result = generate_option_premium(
            self.cfg.underlying,
            mock=self.mock,
            mock_spot=sig.spot,
            tradability=self.cfg.tradability,
        )
        chain = result.chain
        if chain.empty:
            return None
        cand = chain[(chain["option_type"] == side) & (chain["tradable"])].copy()
        if cand.empty:
            cand = chain[chain["option_type"] == side].copy()
        if cand.empty:
            return None

        cand["abs_delta"] = cand["delta"].abs()
        cand["delta_gap"] = (cand["abs_delta"] - self.cfg.target_delta).abs()
        pick = cand.sort_values(["delta_gap", "quality_score"],
                                ascending=[True, False]).iloc[0]

        delta = abs(float(pick["delta"])) or 0.5
        opt_entry = float(pick["mid"]) if pick["mid"] > 0 else float(pick["last_price"])
        underlying_risk = sig.risk
        underlying_reward = sig.reward

        struct_sl = delta * underlying_risk
        cap_sl = self.cfg.max_premium_sl_pct / 100.0 * opt_entry
        sl_pts = min(struct_sl, cap_sl) if cap_sl > 0 else struct_sl
        opt_stop = max(round(opt_entry - sl_pts, 2), 0.05)
        opt_target = round(opt_entry + delta * underlying_reward, 2)

        risk_prem = opt_entry - opt_stop
        opt_tp1 = round(opt_entry + self.cfg.tp1_r * risk_prem, 2) if risk_prem > 0 else opt_entry
        opt_rr = round((opt_target - opt_entry) / risk_prem, 2) if risk_prem > 0 else 0.0
        risk_pct = round(risk_prem / opt_entry * 100, 1) if opt_entry else 0.0

        return TradePlan(
            signal=sig,
            option_type=side,
            strike=float(pick["strike"]),
            security_id=pick.get("security_id"),
            delta=round(delta, 4),
            option_entry=round(opt_entry, 2),
            option_stop=opt_stop,
            option_target=opt_target,
            option_tp1=opt_tp1,
            option_rr=opt_rr,
            premium_risk_pct=risk_pct,
            lot_size=int(pick["lot_size"]),
            lots=self.cfg.lots,
            quality_score=float(pick["quality_score"]),
            liquidity_tier=str(pick["liquidity_tier"]),
            expiry=result.expiry,
            tp1_size=self.cfg.tp1_size,
            move_to_be=self.cfg.move_to_be,
        )

    # -- live loop ---------------------------------------------------------
    def run_live(self, poll_seconds: float = 30.0, max_iters: Optional[int] = None,
                 on_plan=None) -> None:
        """Poll candles and emit trade plans. Ctrl-C to stop.

        `on_plan(plan)` callback is invoked for each new plan; defaults to print.
        Deduplicates by candle index so a setup is only announced once.
        """
        on_plan = on_plan or (lambda p: print(p.summary + "\n"))
        last_idx = -1
        it = 0
        while max_iters is None or it < max_iters:
            try:
                df = self.candles(self.cfg.interval)
                if not df.empty:
                    plan = self.decide(df)
                    if plan and plan.signal.index != last_idx:
                        last_idx = plan.signal.index
                        on_plan(plan)
            except Exception as exc:  # keep the loop alive on transient errors
                print(f"[engine] error: {exc}")
            it += 1
            if max_iters is None or it < max_iters:
                _time.sleep(poll_seconds)
