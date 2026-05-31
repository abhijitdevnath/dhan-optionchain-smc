"""Backtest harness for the SMC signal model.

Walks the candle series, takes one trade at a time (no overlapping positions),
and resolves each on subsequent candles: stop or target first wins. Reports the
metrics that actually matter for a scalping edge: win rate, average planned RR,
realised expectancy in R, and profit factor.

This is how you *verify* a claimed win rate rather than assume it. Run it on
real Dhan intraday history before risking capital.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

from .signals import SignalConfig, SmcSignal, scan_signals
from .structure import market_structure


@dataclass
class Trade:
    signal: SmcSignal
    exit_index: int
    exit_price: float
    outcome: str           # "win" | "loss" | "timeout"
    r_multiple: float      # realised profit in units of initial risk


@dataclass
class BacktestResult:
    trades: List[Trade] = field(default_factory=list)
    n_signals: int = 0

    @property
    def n_trades(self) -> int:
        return len(self.trades)

    @property
    def wins(self) -> int:
        return sum(1 for t in self.trades if t.r_multiple > 1e-9)

    @property
    def break_evens(self) -> int:
        return sum(1 for t in self.trades if abs(t.r_multiple) <= 1e-9)

    @property
    def losses(self) -> int:
        return sum(1 for t in self.trades if t.r_multiple < -1e-9)

    @property
    def win_rate(self) -> float:
        """Percentage of trades that close net positive (green rate)."""
        return round(100.0 * self.wins / self.n_trades, 2) if self.n_trades else 0.0

    @property
    def avg_planned_rr(self) -> float:
        return round(sum(t.signal.rr for t in self.trades) / self.n_trades, 2) if self.n_trades else 0.0

    @property
    def expectancy_r(self) -> float:
        return round(sum(t.r_multiple for t in self.trades) / self.n_trades, 3) if self.n_trades else 0.0

    @property
    def total_r(self) -> float:
        return round(sum(t.r_multiple for t in self.trades), 2)

    @property
    def profit_factor(self) -> float:
        gains = sum(t.r_multiple for t in self.trades if t.r_multiple > 0)
        losses = -sum(t.r_multiple for t in self.trades if t.r_multiple < 0)
        if losses == 0:
            return float("inf") if gains > 0 else 0.0
        return round(gains / losses, 2)

    @property
    def max_drawdown_r(self) -> float:
        peak = 0.0
        equity = 0.0
        mdd = 0.0
        for t in self.trades:
            equity += t.r_multiple
            peak = max(peak, equity)
            mdd = min(mdd, equity - peak)
        return round(mdd, 2)

    @property
    def summary(self) -> str:
        return (
            f"signals={self.n_signals} trades={self.n_trades} "
            f"win_rate={self.win_rate}% (W{self.wins}/BE{self.break_evens}/L{self.losses}) "
            f"avg_planned_RR={self.avg_planned_rr} "
            f"expectancy={self.expectancy_r}R total={self.total_r}R "
            f"profit_factor={self.profit_factor} maxDD={self.max_drawdown_r}R"
        )


def _htf_bias_at(htf_df: pd.DataFrame, ts, strength: int):
    """Higher-timeframe trend using only candles up to `ts` (no look-ahead)."""
    sub = htf_df[htf_df["ts"] <= ts]
    if len(sub) < strength * 2 + 2:
        return None
    return market_structure(sub, strength).trend


def backtest(
    df: pd.DataFrame,
    cfg: Optional[SignalConfig] = None,
    *,
    htf_df: Optional[pd.DataFrame] = None,
    strategies=None,
    use_bias: Optional[bool] = None,
    max_hold: int = 30,
    allow_overlap: bool = False,
    tp1_r: float = 0.75,
    tp1_size: float = 0.5,
    move_to_be: bool = True,
) -> BacktestResult:
    """Run the model over `df` and resolve each signal on future candles.

    `strategies` selects which models generate signals (a list of names, "all",
    or None for the default pullback model). When given, HTF bias is handled
    inside the strategy scan; otherwise the legacy per-signal bias filter applies.

    Exit model (scale-out): take `tp1_size` of the position at `tp1_r` (in units
    of risk); if `move_to_be`, the stop is then moved to breakeven and the
    remainder runs to the full structural target. This raises the proportion of
    trades that close green while preserving reward on the runners. Set
    `tp1_size=0` to disable and use a single full-target exit.
    """
    cfg = cfg or SignalConfig()

    if strategies is not None:
        from .strategies import scan_strategies
        if use_bias is None:
            use_bias = htf_df is not None
        signals = scan_strategies(df, cfg, strategies, htf_df=htf_df,
                                  use_bias=use_bias)
    elif htf_df is not None:
        # Generate signals; HTF bias applied per-signal to avoid look-ahead.
        raw = scan_signals(df, cfg, htf_bias=None)
        signals = []
        for s in raw:
            bias = _htf_bias_at(htf_df, s.ts, cfg.swing_strength)
            if bias is None or bias == s.direction:
                signals.append(s)
    else:
        signals = scan_signals(df, cfg, htf_bias=None)

    res = BacktestResult(n_signals=len(signals))
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    n = len(df)
    busy_until = -1

    for s in signals:
        if not allow_overlap and s.index <= busy_until:
            continue
        entry, stop, target = s.entry, s.stop, s.target
        risk = abs(entry - stop)
        if risk <= 0:
            continue
        bull = s.direction == "bull"
        tp1_price = entry + tp1_r * risk if bull else entry - tp1_r * risk
        cur_stop = stop
        tp1_done = False
        realised = 0.0
        rem = 1.0
        exit_idx = min(s.index + max_hold, n - 1)
        outcome = "timeout"
        exit_price = closes[exit_idx]

        for k in range(s.index + 1, min(s.index + max_hold, n - 1) + 1):
            hi, lo = highs[k], lows[k]
            hit_stop = (lo <= cur_stop) if bull else (hi >= cur_stop)
            hit_tp1 = (hi >= tp1_price) if bull else (lo <= tp1_price)
            hit_tgt = (hi >= target) if bull else (lo <= target)

            # stop checked first (conservative: same-candle stop wins)
            if hit_stop:
                stop_r = (cur_stop - entry) / risk if bull else (entry - cur_stop) / risk
                realised += rem * stop_r
                outcome = "win" if realised > 1e-9 else ("be" if abs(realised) <= 1e-9 else "loss")
                exit_price, exit_idx = cur_stop, k
                rem = 0.0
                break
            if tp1_size > 0 and not tp1_done and hit_tp1:
                realised += tp1_size * tp1_r
                rem -= tp1_size
                tp1_done = True
                if move_to_be:
                    cur_stop = entry
                if rem <= 1e-9:
                    outcome, exit_price, exit_idx = "win", tp1_price, k
                    break
                continue
            if hit_tgt:
                full_r = abs(target - entry) / risk
                realised += rem * full_r
                outcome, exit_price, exit_idx = "win", target, k
                rem = 0.0
                break

        if rem > 1e-9:
            # timed out: mark remainder to last close
            last_r = (exit_price - entry) / risk if bull else (entry - exit_price) / risk
            realised += rem * last_r
            outcome = "win" if realised > 1e-9 else ("be" if abs(realised) <= 1e-9 else "loss")

        res.trades.append(Trade(s, exit_idx, round(float(exit_price), 2),
                                outcome, round(float(realised), 3)))
        busy_until = exit_idx

    return res
