"""Paper-trading engine with persistent logging.

Runs the SMC engine without sending real orders so you can measure the *actual*
win rate over time before risking capital. Each trade plan opens a paper
position; subsequent candles drive a state machine that mirrors the backtest
exit logic (scale-out at TP1 -> move stop to breakeven -> runner to TP2, with a
conservative "stop checked first" rule). Every open/partial/close event is
appended to a JSONL log, and running statistics are available at any time.

Two ways to run:
  * ``replay(df)``  - feed historical candles to get a deterministic dry-run
    (great for "how would this have done on yesterday/last 60 days").
  * ``run_live(...)`` - poll the live engine and update positions in real time.
"""

from __future__ import annotations

import json
import os
import time as _time
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

import pandas as pd

from .engine import EngineConfig, ScalpEngine, TradePlan


@dataclass
class PaperPosition:
    pos_id: int
    ts_open: object
    direction: str            # 'bull' / 'bear'
    entry: float
    stop: float
    target: float
    tp1_price: float
    tp1_size: float
    move_to_be: bool
    # option context (for estimated premium PnL)
    option_type: str
    strike: float
    option_entry: float
    option_stop: float
    lot_size: int
    lots: int
    # mutable state
    cur_stop: float = 0.0
    remaining: float = 1.0
    tp1_done: bool = False
    realised_r: float = 0.0
    state: str = "open"        # open | partial | closed
    outcome: str = ""          # win | loss | be | timeout
    ts_close: object = None
    bars_held: int = 0
    # realised option sell legs: list of (raw_premium, quantity)
    sell_legs: List = field(default_factory=list)

    def __post_init__(self):
        self.cur_stop = self.stop

    @property
    def risk(self) -> float:
        return abs(self.entry - self.stop)

    @property
    def full_r(self) -> float:
        r = self.risk
        return abs(self.target - self.entry) / r if r else 0.0

    @property
    def qty(self) -> int:
        return int(self.lot_size * self.lots)

    @property
    def opt_risk(self) -> float:
        return max(self.option_entry - self.option_stop, 0.0)

    def _record_sell(self, fraction: float, leg_r: float) -> None:
        """Record an option sell leg priced consistently with `leg_r`.

        Option (long CE/PE) premium at a given R is entry +/- ... but in premium
        space every leg maps linearly: premium = option_entry + leg_r * opt_risk,
        so a -1R leg sells at option_stop and a full-target leg at option_target.
        """
        if fraction <= 0:
            return
        premium = max(self.option_entry + leg_r * self.opt_risk, 0.0)
        self.sell_legs.append((premium, fraction * self.qty))

    def _close(self, ts) -> None:
        self.state = "closed"
        self.ts_close = ts
        if abs(self.realised_r) <= 1e-9:
            self.outcome = "be"
        elif self.realised_r > 0:
            self.outcome = "win"
        else:
            self.outcome = "loss"

    def update(self, high: float, low: float, ts) -> List[dict]:
        """Apply one candle to the position. Returns a list of fill events."""
        if self.state == "closed":
            return []
        self.bars_held += 1
        bull = self.direction == "bull"
        events: List[dict] = []

        hit_stop = (low <= self.cur_stop) if bull else (high >= self.cur_stop)
        hit_tp1 = (high >= self.tp1_price) if bull else (low <= self.tp1_price)
        hit_tgt = (high >= self.target) if bull else (low <= self.target)

        # Conservative: a stop touch in the same candle resolves first.
        if hit_stop:
            stop_r = (self.cur_stop - self.entry) / self.risk if bull \
                else (self.entry - self.cur_stop) / self.risk
            self.realised_r += self.remaining * stop_r
            self._record_sell(self.remaining, stop_r)
            self.remaining = 0.0
            events.append({"type": "stop", "price": self.cur_stop, "ts": str(ts)})
            self._close(ts)
            return events

        if self.tp1_size > 0 and not self.tp1_done and hit_tp1:
            tp1_r = (self.tp1_price - self.entry) / self.risk if bull \
                else (self.entry - self.tp1_price) / self.risk
            self.realised_r += self.tp1_size * tp1_r
            self._record_sell(self.tp1_size, tp1_r)
            self.remaining -= self.tp1_size
            self.tp1_done = True
            self.state = "partial"
            if self.move_to_be:
                self.cur_stop = self.entry
            events.append({"type": "tp1", "price": self.tp1_price,
                           "size": self.tp1_size, "ts": str(ts)})
            if self.remaining <= 1e-9:
                self._close(ts)
                return events

        if hit_tgt:
            self.realised_r += self.remaining * self.full_r
            self._record_sell(self.remaining, self.full_r)
            self.remaining = 0.0
            events.append({"type": "target", "price": self.target, "ts": str(ts)})
            self._close(ts)

        return events

    def force_close(self, price: float, ts) -> dict:
        bull = self.direction == "bull"
        r = (price - self.entry) / self.risk if bull else (self.entry - price) / self.risk
        self.realised_r += self.remaining * r
        self._record_sell(self.remaining, r)
        self.remaining = 0.0
        self._close(ts)
        self.outcome = "timeout"
        return {"type": "timeout", "price": price, "ts": str(ts)}

    @property
    def gross_premium_pnl(self) -> float:
        """Gross premium PnL = realised R x initial option risk x qty."""
        return round(self.realised_r * self.opt_risk * self.qty, 2)

    # backward-compatible alias
    @property
    def est_premium_pnl(self) -> float:
        return self.gross_premium_pnl

    def cost_breakdown(self, costs) -> dict:
        """Charges + slippage for this position's actual legs, via a CostModel."""
        if costs is None or self.qty <= 0:
            return {"total": 0.0, "gross": self.gross_premium_pnl,
                    "net": self.gross_premium_pnl, "slippage": 0.0}
        # Buy leg: full quantity at entry premium (slipped up).
        buy_fill = costs.slip(self.option_entry, "buy")
        legs = [("buy", buy_fill, self.qty)]
        # Sell legs: each realised exit, slipped down.
        gross_fill_pnl = 0.0
        for raw_premium, qty in self.sell_legs:
            sell_fill = costs.slip(raw_premium, "sell")
            legs.append(("sell", sell_fill, qty))
            gross_fill_pnl += (sell_fill - buy_fill) * qty
        charges = costs.round_trip(legs)
        # Slippage cost = difference between ideal gross and slipped gross PnL.
        slippage_cost = round(self.gross_premium_pnl - gross_fill_pnl, 2)
        net = round(gross_fill_pnl - charges["total"], 2)
        return {
            "charges": charges["total"],
            "charges_breakdown": charges,
            "slippage": slippage_cost,
            "gross": self.gross_premium_pnl,
            "net": net,
        }

    def record(self, costs=None) -> dict:
        rec = {
            "pos_id": self.pos_id, "ts_open": str(self.ts_open),
            "ts_close": str(self.ts_close) if self.ts_close else None,
            "direction": self.direction, "option_type": self.option_type,
            "strike": self.strike, "entry": self.entry, "stop": self.stop,
            "target": self.target, "tp1_price": self.tp1_price,
            "state": self.state, "outcome": self.outcome,
            "realised_r": round(self.realised_r, 3), "bars_held": self.bars_held,
            "option_entry": self.option_entry, "option_stop": self.option_stop,
            "lot_size": self.lot_size, "lots": self.lots,
            "gross_premium_pnl": self.gross_premium_pnl,
        }
        if costs is not None:
            cb = self.cost_breakdown(costs)
            rec["charges"] = cb["charges"]
            rec["slippage"] = cb["slippage"]
            rec["net_premium_pnl"] = cb["net"]
        return rec


class PaperTradeLog:
    """Append-only JSONL log of paper-trade events."""

    def __init__(self, path: str = "data/paper/trades.jsonl"):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # Touch the file so it exists even before the first trade is logged.
        if not os.path.exists(path):
            open(path, "a").close()

    def append(self, kind: str, payload: dict) -> None:
        rec = {"logged_at": datetime.utcnow().isoformat(), "kind": kind, **payload}
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")

    def load(self) -> List[dict]:
        if not os.path.exists(self.path):
            return []
        with open(self.path) as fh:
            return [json.loads(ln) for ln in fh if ln.strip()]


@dataclass
class PaperStats:
    n_closed: int = 0
    wins: int = 0
    losses: int = 0
    be: int = 0
    total_r: float = 0.0
    gross_pnl: float = 0.0
    charges: float = 0.0
    slippage: float = 0.0
    net_pnl: float = 0.0

    @property
    def win_rate(self) -> float:
        return round(100.0 * self.wins / self.n_closed, 2) if self.n_closed else 0.0

    @property
    def expectancy_r(self) -> float:
        return round(self.total_r / self.n_closed, 3) if self.n_closed else 0.0

    @property
    def summary(self) -> str:
        return (
            f"paper: closed={self.n_closed} win_rate={self.win_rate}% "
            f"(W{self.wins}/BE{self.be}/L{self.losses}) "
            f"expectancy={self.expectancy_r}R total={round(self.total_r,2)}R | "
            f"gross={round(self.gross_pnl,0)} costs={round(self.charges+self.slippage,0)} "
            f"(chg {round(self.charges,0)}+slip {round(self.slippage,0)}) "
            f"NET={round(self.net_pnl,0)}"
        )


class PaperTrader:
    """Drives the SMC engine in paper mode and tracks/logs positions."""

    def __init__(self, engine: ScalpEngine, log: Optional[PaperTradeLog] = None,
                 max_hold: int = 30, allow_concurrent: bool = False, costs=None):
        self.engine = engine
        self.log = log or PaperTradeLog()
        self.max_hold = max_hold
        self.allow_concurrent = allow_concurrent
        self.costs = costs
        self.open: List[PaperPosition] = []
        self.closed: List[PaperPosition] = []
        self._next_id = 1
        self._last_signal_index = -1

    # -- core stepping -----------------------------------------------------
    def _update_open(self, high: float, low: float, ts) -> None:
        still_open: List[PaperPosition] = []
        for pos in self.open:
            events = pos.update(high, low, ts)
            for ev in events:
                self.log.append("fill", {"pos_id": pos.pos_id, **ev})
            if pos.state == "closed":
                self.closed.append(pos)
                self.log.append("close", pos.record(self.costs))
            elif pos.bars_held >= self.max_hold:
                ev = pos.force_close(price=(high + low) / 2.0, ts=ts)
                self.log.append("fill", {"pos_id": pos.pos_id, **ev})
                self.closed.append(pos)
                self.log.append("close", pos.record(self.costs))
            else:
                still_open.append(pos)
        self.open = still_open

    def _open_from_plan(self, plan: TradePlan) -> PaperPosition:
        s = plan.signal
        risk = abs(s.entry - s.stop)
        tp1_r = self.engine.cfg.tp1_r
        tp1_index = (s.entry + tp1_r * risk) if s.direction == "bull" \
            else (s.entry - tp1_r * risk)
        pos = PaperPosition(
            pos_id=self._next_id, ts_open=s.ts, direction=s.direction,
            entry=s.entry, stop=s.stop, target=s.target,
            tp1_price=round(tp1_index, 2),
            tp1_size=plan.tp1_size, move_to_be=plan.move_to_be,
            option_type=plan.option_type, strike=plan.strike,
            option_entry=plan.option_entry, option_stop=plan.option_stop,
            lot_size=plan.lot_size, lots=plan.lots,
        )
        self._next_id += 1
        self.open.append(pos)
        self.log.append("open", {**pos.record(self.costs), "reasons": s.reasons,
                                 "grade": s.grade, "confluence": s.confluence,
                                 "option_target": plan.option_target,
                                 "option_tp1": plan.option_tp1})
        return pos

    def step(self, window_df: pd.DataFrame, *, htf_bias=None,
             range_df: Optional[pd.DataFrame] = None) -> Optional[PaperPosition]:
        """Process the latest candle of `window_df`: update opens, maybe open new."""
        if window_df.empty:
            return None
        last = window_df.iloc[-1]
        self._update_open(float(last["high"]), float(last["low"]), last["ts"])

        if self.open and not self.allow_concurrent:
            return None
        from .strategies import generate_latest
        sig = generate_latest(window_df, self.engine.cfg.signal,
                              self.engine.cfg.strategies, htf_df=range_df,
                              use_bias=self.engine.cfg.use_htf_bias)
        if sig is None or sig.index == self._last_signal_index:
            return None
        self._last_signal_index = sig.index
        plan = self.engine.map_to_option(sig)
        if plan is None:
            return None
        return self._open_from_plan(plan)

    # -- replay & live -----------------------------------------------------
    def replay(self, df: pd.DataFrame, *, htf_df: Optional[pd.DataFrame] = None,
               warmup: int = 60) -> PaperStats:
        """Deterministically replay historical candles through the trader.

        Signals are precomputed once (look-ahead-safe, same logic as the
        backtest) and the per-candle loop only drives the position state machine
        and opens positions when a precomputed signal fires. This keeps replay
        O(n) instead of recomputing concepts every candle.
        """
        from .strategies import scan_strategies

        cfg = self.engine.cfg.signal
        signals = scan_strategies(df, cfg, self.engine.cfg.strategies,
                                  htf_df=htf_df,
                                  use_bias=self.engine.cfg.use_htf_bias)
        sig_by_index = {}
        for s in signals:
            sig_by_index.setdefault(s.index, s)

        highs = df["high"].to_numpy()
        lows = df["low"].to_numpy()
        ts_col = df["ts"].to_numpy()
        for i in range(min(warmup, len(df)), len(df)):
            self._update_open(float(highs[i]), float(lows[i]), ts_col[i])
            if i in sig_by_index and not (self.open and not self.allow_concurrent):
                plan = self.engine.map_to_option(sig_by_index[i])
                if plan is not None:
                    self._open_from_plan(plan)

        # close any stragglers at the last price
        last = df.iloc[-1]
        for pos in list(self.open):
            ev = pos.force_close(float(last["close"]), last["ts"])
            self.log.append("fill", {"pos_id": pos.pos_id, **ev})
            self.closed.append(pos)
            self.log.append("close", pos.record(self.costs))
        self.open = []
        return self.stats()

    def run_live(self, poll_seconds: float = 30.0, max_iters: Optional[int] = None) -> None:
        it = 0
        print("Paper trading live. Ctrl-C to stop.")
        while max_iters is None or it < max_iters:
            try:
                df = self.engine.candles(self.engine.cfg.interval)
                bias = self.engine.htf_bias() if self.engine.cfg.use_htf_bias else None
                pos = self.step(df, htf_bias=bias)
                if pos is not None:
                    print(f"OPEN  #{pos.pos_id} {pos.option_type} {pos.strike:g} "
                          f"{pos.direction} entry={pos.entry}")
                print(self.stats().summary)
            except Exception as exc:
                print(f"[paper] error: {exc}")
            it += 1
            if max_iters is None or it < max_iters:
                _time.sleep(poll_seconds)

    # -- stats -------------------------------------------------------------
    def stats(self) -> PaperStats:
        st = PaperStats()
        for p in self.closed:
            st.n_closed += 1
            st.total_r += p.realised_r
            st.gross_pnl += p.gross_premium_pnl
            if self.costs is not None:
                cb = p.cost_breakdown(self.costs)
                st.charges += cb["charges"]
                st.slippage += cb["slippage"]
                st.net_pnl += cb["net"]
            else:
                st.net_pnl += p.gross_premium_pnl
            if p.realised_r > 1e-9:
                st.wins += 1
            elif p.realised_r < -1e-9:
                st.losses += 1
            else:
                st.be += 1
        return st
