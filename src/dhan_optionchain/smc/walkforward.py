"""Walk-forward analysis for the SMC model.

Why: a single backtest over all history invites curve-fitting. Walk-forward
optimisation tunes parameters on an in-sample window, then measures performance
on the *next, unseen* out-of-sample window, and rolls forward. The aggregated
out-of-sample result is a far more honest estimate of live win rate / expectancy.

No look-ahead: for each fold, optimisation only sees the training slice, and
out-of-sample trades are only counted if their entry falls inside the test
window (a warmup prefix supplies structural context; a tail allows open trades
to resolve).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from .backtest import BacktestResult, backtest
from .signals import SignalConfig

# Reasonable default search space (kept small so it runs fast).
DEFAULT_GRID: Dict[str, list] = {
    "min_rr": [2.0, 2.5, 3.0],
    "min_confluence": [5.0, 5.5, 6.0],
}


@dataclass
class Fold:
    index: int
    train_start_ts: object
    test_start_ts: object
    test_end_ts: object
    best_params: dict
    train_metric: float
    oos: BacktestResult

    @property
    def line(self) -> str:
        return (
            f"fold {self.index}: params={self.best_params} "
            f"train_{_objname}={self.train_metric} "
            f"-> OOS trades={self.oos.n_trades} win={self.oos.win_rate}% "
            f"exp={self.oos.expectancy_r}R PF={self.oos.profit_factor}"
        )


_objname = "obj"


@dataclass
class WalkForwardResult:
    folds: List[Fold] = field(default_factory=list)
    oos: BacktestResult = field(default_factory=BacktestResult)

    @property
    def summary(self) -> str:
        return f"WALK-FORWARD (out-of-sample): {self.oos.summary}"


def _objective_value(res: BacktestResult, objective: str) -> float:
    if res.n_trades == 0:
        return float("-inf")
    if objective == "expectancy":
        return res.expectancy_r
    if objective == "profit_factor":
        pf = res.profit_factor
        return pf if pf != float("inf") else 1e6
    if objective == "total_r":
        return res.total_r
    if objective == "win_rate":
        return res.win_rate
    return res.expectancy_r


def _make_cfg(base: SignalConfig, params: dict) -> SignalConfig:
    cfg = SignalConfig(**{**base.__dict__})
    for k, v in params.items():
        setattr(cfg, k, v)
    return cfg


def walk_forward(
    df: pd.DataFrame,
    *,
    base_cfg: Optional[SignalConfig] = None,
    grid: Optional[Dict[str, list]] = None,
    train_bars: int = 800,
    test_bars: int = 200,
    step_bars: Optional[int] = None,
    warmup_bars: int = 60,
    objective: str = "expectancy",
    min_train_trades: int = 5,
    htf_df: Optional[pd.DataFrame] = None,
    strategies=None,
    max_hold: int = 30,
    tp1_r: float = 0.75,
    tp1_size: float = 0.5,
    move_to_be: bool = True,
) -> WalkForwardResult:
    """Run rolling train/optimise -> test/evaluate folds across `df`."""
    base_cfg = base_cfg or SignalConfig()
    grid = grid or DEFAULT_GRID
    step_bars = step_bars or test_bars
    n = len(df)

    keys = list(grid.keys())
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*grid.values())]

    wf = WalkForwardResult()
    fold_idx = 0
    train_start = 0
    while train_start + train_bars + test_bars <= n:
        tr_a, tr_b = train_start, train_start + train_bars
        te_a, te_b = tr_b, min(tr_b + test_bars, n)
        train_df = df.iloc[tr_a:tr_b].reset_index(drop=True)

        # optimise on training slice
        best_params, best_metric, best_cfg = None, float("-inf"), base_cfg
        for params in combos:
            cfg = _make_cfg(base_cfg, params)
            res = backtest(train_df, cfg, strategies=strategies, max_hold=max_hold,
                           tp1_r=tp1_r, tp1_size=tp1_size, move_to_be=move_to_be)
            if res.n_trades < min_train_trades:
                continue
            metric = _objective_value(res, objective)
            if metric > best_metric:
                best_params, best_metric, best_cfg = params, metric, cfg
        if best_params is None:
            best_params, best_metric, best_cfg = {}, float("nan"), base_cfg

        # evaluate out-of-sample: warmup prefix for context + tail for resolution
        sub_a = max(0, te_a - warmup_bars)
        sub_b = min(n, te_b + max_hold)
        sub = df.iloc[sub_a:sub_b].reset_index(drop=True)
        te_start_ts = df["ts"].iloc[te_a]
        te_end_ts = df["ts"].iloc[te_b - 1]
        sub_htf = None
        if htf_df is not None:
            sub_htf = htf_df[htf_df["ts"] <= te_end_ts].reset_index(drop=True)

        oos_res = backtest(sub, best_cfg, htf_df=sub_htf, strategies=strategies,
                           max_hold=max_hold, tp1_r=tp1_r, tp1_size=tp1_size,
                           move_to_be=move_to_be)
        # keep only trades whose entry is inside the pure test window
        kept = [t for t in oos_res.trades if te_start_ts <= t.signal.ts <= te_end_ts]

        fold_oos = BacktestResult(trades=kept, n_signals=len(kept))
        wf.folds.append(Fold(
            index=fold_idx, train_start_ts=df["ts"].iloc[tr_a],
            test_start_ts=te_start_ts, test_end_ts=te_end_ts,
            best_params=best_params, train_metric=round(best_metric, 3)
            if best_metric == best_metric else None, oos=fold_oos,
        ))
        wf.oos.trades.extend(kept)
        wf.oos.n_signals += len(kept)

        fold_idx += 1
        train_start += step_bars

    return wf
