"""CLI for the SMC/ICT scalping engine:  ``python -m dhan_optionchain.smc ...``"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

import pandas as pd

from ..config import Settings
from ..tradability import TradabilityConfig
from .backtest import backtest
from .candles import fetch_intraday, generate_mock_candles, CandleSource
from .engine import EngineConfig, ScalpEngine
from .signals import SignalConfig
from .structure import market_structure


def _signal_cfg(args) -> SignalConfig:
    cfg = SignalConfig(
        min_rr=args.min_rr,
        min_confluence=args.min_confluence,
        require_killzone=not args.ignore_killzone,
        require_fvg=not args.no_require_fvg,
    )
    return cfg


def _engine(args, mock: bool) -> ScalpEngine:
    strategies = _strategy_list(args)
    ecfg = EngineConfig(
        underlying=args.underlying,
        interval=str(args.interval),
        htf_interval=str(args.htf_interval),
        range_interval=str(getattr(args, "range_interval", args.htf_interval)),
        use_htf_bias=not args.no_htf,
        strategies=strategies,
        target_delta=args.target_delta,
        max_premium_sl_pct=args.max_premium_sl_pct,
        lots=args.lots,
        signal=_signal_cfg(args),
        tradability=TradabilityConfig(
            min_oi=args.min_oi, min_volume=args.min_volume,
            max_spread_pct=args.max_spread_pct, max_dist_pct=args.max_dist_pct,
        ),
    )
    return ScalpEngine(ecfg, Settings.from_env(), mock=mock)


def _strategy_list(args):
    raw = getattr(args, "strategy", None) or "pullback"
    if raw == "all":
        return ["pullback", "turtle_soup", "crt"]
    return [s.strip() for s in raw.split(",") if s.strip()]


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("underlying", nargs="?", default="NIFTY")
    p.add_argument("--mock", action="store_true", help="Use synthetic data (no credentials).")
    p.add_argument("--interval", default="1", help="Entry timeframe minutes (1/5/15/25/60).")
    p.add_argument("--htf-interval", default="15", help="Higher timeframe for bias.")
    p.add_argument("--no-htf", action="store_true", help="Disable HTF bias filter.")
    p.add_argument("--min-rr", type=float, default=2.0)
    p.add_argument("--min-confluence", type=float, default=5.0)
    p.add_argument("--ignore-killzone", action="store_true")
    p.add_argument("--no-require-fvg", action="store_true")
    p.add_argument("--target-delta", type=float, default=0.5)
    p.add_argument("--max-premium-sl-pct", type=float, default=35.0)
    p.add_argument("--lots", type=int, default=1)
    p.add_argument("--min-oi", type=int, default=50_000)
    p.add_argument("--min-volume", type=int, default=50_000)
    p.add_argument("--max-spread-pct", type=float, default=2.5)
    p.add_argument("--max-dist-pct", type=float, default=6.0)
    p.add_argument("--mock-seed", type=int, default=7)
    p.add_argument("--mock-n", type=int, default=375)
    p.add_argument("--mock-sessions", type=int, default=40,
                   help="Backtest only: number of synthetic sessions to aggregate.")
    p.add_argument("--source", choices=["mock", "yahoo", "dhan"], default=None,
                   help="Data source for backtest/walkforward/paper. "
                        "yahoo = real public index candles (no credentials).")
    p.add_argument("--strategy", default="pullback",
                   help="Comma list of strategies or 'all': pullback,turtle_soup,crt")
    p.add_argument("--range-interval", default="60",
                   help="HTF interval used as the CRT 'range' candle (minutes).")
    p.add_argument("--yf-interval", default="15m", help="Yahoo entry interval (1m/5m/15m/60m).")
    p.add_argument("--yf-range", default="60d", help="Yahoo entry range (e.g. 7d/60d/730d).")
    p.add_argument("--yf-htf-interval", default="60m", help="Yahoo HTF interval for bias.")
    p.add_argument("--yf-htf-range", default="60d", help="Yahoo HTF range.")


def _load_candles(args, *, entry: bool):
    """Return (entry_or_htf) candles from the selected source."""
    from .datafeed import fetch_yahoo
    src = args.source or ("mock" if args.mock else "dhan")
    if src == "yahoo":
        if entry:
            return fetch_yahoo(args.underlying, interval=args.yf_interval, range_=args.yf_range)
        return fetch_yahoo(args.underlying, interval=args.yf_htf_interval, range_=args.yf_htf_range)
    if src == "dhan":
        eng = _engine(args, mock=False)
        if entry:
            return eng.candles(args.interval, lookback_minutes=20 * 375)
        return eng.candles(args.htf_interval, lookback_minutes=80 * 375)
    # mock
    from .candles import generate_mock_candles, resample_ohlc
    step = int(args.interval) if str(args.interval).isdigit() else 1
    ltf = generate_mock_candles(n=args.mock_n, interval_minutes=step, seed=args.mock_seed)
    if entry:
        return ltf
    return resample_ohlc(ltf, f"{int(args.range_interval)}min")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dhan-smc",
        description="SMC/ICT scalping engine for Indian index options.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("decide", help="Produce a trade plan from the latest data.")
    _add_common(sp)

    sp = sub.add_parser("backtest", help="Backtest the model and report win rate / expectancy.")
    _add_common(sp)
    sp.add_argument("--max-hold", type=int, default=40, help="Max candles to hold a trade.")
    sp.add_argument("--tp1-r", type=float, default=0.75, help="First partial target in R.")
    sp.add_argument("--tp1-size", type=float, default=0.5, help="Fraction taken at TP1 (0=off).")
    sp.add_argument("--no-breakeven", action="store_true", help="Don't move stop to BE after TP1.")
    sp.add_argument("--show-trades", action="store_true")

    sp = sub.add_parser("live", help="Poll live data and stream trade plans.")
    _add_common(sp)
    sp.add_argument("--poll-seconds", type=float, default=30.0)
    sp.add_argument("--max-iters", type=int, default=None)

    sp = sub.add_parser("walkforward",
                        help="Walk-forward optimise+validate; reports out-of-sample win rate.")
    _add_common(sp)
    sp.add_argument("--train-bars", type=int, default=500)
    sp.add_argument("--test-bars", type=int, default=150)
    sp.add_argument("--objective", default="expectancy",
                    choices=["expectancy", "profit_factor", "total_r", "win_rate"])
    sp.add_argument("--max-hold", type=int, default=20)
    sp.add_argument("--tp1-r", type=float, default=0.75)
    sp.add_argument("--tp1-size", type=float, default=0.5)
    sp.add_argument("--no-breakeven", action="store_true")
    sp.add_argument("--show-folds", action="store_true")

    sp = sub.add_parser("paper",
                        help="Paper-trade (live) or replay history; logs trades and win rate.")
    _add_common(sp)
    sp.add_argument("--replay", action="store_true", help="Replay historical candles instead of live.")
    sp.add_argument("--log-path", default="data/paper/trades.jsonl")
    sp.add_argument("--max-hold", type=int, default=20)
    sp.add_argument("--poll-seconds", type=float, default=30.0)
    sp.add_argument("--max-iters", type=int, default=None)
    sp.add_argument("--stats", action="store_true", help="Just print stats from the log and exit.")
    sp.add_argument("--costs", choices=["none", "default", "conservative"], default="default",
                    help="Transaction-cost+slippage model applied to net PnL.")
    sp.add_argument("--slippage-bps", type=float, default=None,
                    help="Override slippage per fill side, in bps of premium.")
    sp.add_argument("--lot-size", type=int, default=None,
                    help="Override contract lot size for PnL (else from chain).")
    return p


def _mock_candles(args) -> pd.DataFrame:
    step = int(args.interval) if str(args.interval).isdigit() else 1
    return generate_mock_candles(n=args.mock_n, interval_minutes=step,
                                 start_price=25650.0, seed=args.mock_seed)


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)

    try:
        if args.cmd == "decide":
            eng = _engine(args, mock=args.mock)
            df = _mock_candles(args) if args.mock else None
            plan = eng.decide(df)
            if plan is None:
                print("No qualifying setup on the latest candle "
                      "(filters: RR>=%.1f, confluence>=%.1f)." %
                      (args.min_rr, args.min_confluence))
                return 0
            print(plan.summary)
            return 0

        if args.cmd == "backtest":
            cfg = _signal_cfg(args)
            strategies = _strategy_list(args)
            use_bias = not args.no_htf
            if args.mock:
                from .candles import generate_mock_sessions, resample_ohlc
                from .backtest import BacktestResult
                sessions = generate_mock_sessions(
                    n_sessions=args.mock_sessions,
                    candles_per_session=args.mock_n,
                    seed=args.mock_seed,
                )
                agg = BacktestResult()
                rule = f"{int(args.range_interval)}min"
                for df in sessions:
                    htf = resample_ohlc(df, rule) if not df.empty else None
                    r = backtest(df, cfg, htf_df=htf, strategies=strategies,
                                 use_bias=use_bias, max_hold=args.max_hold,
                                 tp1_r=args.tp1_r, tp1_size=args.tp1_size,
                                 move_to_be=not args.no_breakeven)
                    agg.n_signals += r.n_signals
                    agg.trades.extend(r.trades)
                res = agg
            else:
                df = _load_candles(args, entry=True)
                htf = _load_candles(args, entry=False) if (use_bias or
                      "crt" in strategies or "turtle_soup" in strategies) else None
                res = backtest(df, cfg, htf_df=htf, strategies=strategies,
                               use_bias=use_bias, max_hold=args.max_hold,
                               tp1_r=args.tp1_r, tp1_size=args.tp1_size,
                               move_to_be=not args.no_breakeven)
            print(f"BACKTEST [{','.join(strategies)}]:", res.summary)
            if args.show_trades:
                for t in res.trades:
                    print(f"  {t.signal.ts} {t.signal.direction:4} "
                          f"entry={t.signal.entry} stop={t.signal.stop} "
                          f"tgt={t.signal.target} -> {t.outcome:7} {t.r_multiple:+.2f}R "
                          f"[{t.signal.grade}]")
            print("\nNOTE: backtest results are not a guarantee of future performance. "
                  "Validate on real data and forward-test before trading.")
            return 0

        if args.cmd == "live":
            if args.mock:
                print("Live mode needs real credentials; use 'decide --mock' for offline.")
                return 1
            eng = _engine(args, mock=False)
            print("Starting live SMC scalper. Ctrl-C to stop.")
            eng.run_live(poll_seconds=args.poll_seconds, max_iters=args.max_iters)
            return 0

        if args.cmd == "walkforward":
            from .walkforward import walk_forward
            cfg = _signal_cfg(args)
            strategies = _strategy_list(args)
            df = _load_candles(args, entry=True)
            htf = None if args.no_htf else _load_candles(args, entry=False)
            src = args.source or ("mock" if args.mock else "dhan")
            print(f"Loaded {len(df)} candles (source={src}, strategies={','.join(strategies)}). "
                  f"Running walk-forward...")
            wf = walk_forward(
                df, base_cfg=cfg, train_bars=args.train_bars, test_bars=args.test_bars,
                objective=args.objective, htf_df=htf, strategies=strategies,
                max_hold=args.max_hold, tp1_r=args.tp1_r, tp1_size=args.tp1_size,
                move_to_be=not args.no_breakeven,
            )
            if args.show_folds:
                for f in wf.folds:
                    print("  " + f.line)
            print(wf.summary)
            print("\nNOTE: out-of-sample walk-forward is a more honest estimate than a single "
                  "backtest, but still not a guarantee. Forward-test with paper trading next.")
            return 0

        if args.cmd == "paper":
            from .papertrade import PaperTradeLog, PaperTrader
            from .costs import CONSERVATIVE, CostModel
            log = PaperTradeLog(args.log_path)

            # build cost model
            if args.costs == "none":
                costs = None
            elif args.costs == "conservative":
                costs = CONSERVATIVE
            else:
                costs = CostModel()
            if costs is not None and args.slippage_bps is not None:
                costs.slippage_bps = args.slippage_bps

            if args.stats:
                recs = [r for r in log.load() if r.get("kind") == "close"]
                wins = sum(1 for r in recs if r.get("realised_r", 0) > 1e-9)
                tot = sum(r.get("realised_r", 0) for r in recs)
                gross = sum(r.get("gross_premium_pnl", r.get("est_premium_pnl", 0)) for r in recs)
                net = sum(r.get("net_premium_pnl", r.get("gross_premium_pnl", 0)) for r in recs)
                wr = round(100 * wins / len(recs), 2) if recs else 0.0
                print(f"paper log {args.log_path}: closed={len(recs)} win_rate={wr}% "
                      f"total={round(tot,2)}R gross={round(gross,0)} NET={round(net,0)}")
                return 0

            src = args.source or ("mock" if args.mock else "dhan")
            if args.replay or src in ("yahoo", "mock"):
                eng = _engine(args, mock=True)
                df = _load_candles(args, entry=True)
                htf = None if args.no_htf else _load_candles(args, entry=False)
                pt = PaperTrader(eng, log, max_hold=args.max_hold, costs=costs)
                print(f"Replaying {len(df)} candles (source={src}, costs={args.costs}) "
                      f"-> {args.log_path}")
                stats = pt.replay(df, htf_df=htf)
                print(stats.summary)
                print("\nNOTE: net PnL uses configurable statutory/brokerage rates + a "
                      "slippage model; verify rates against your contract notes. "
                      "Run live paper trading to capture real premium behaviour.")
                return 0
            eng = _engine(args, mock=False)
            pt = PaperTrader(eng, log, max_hold=args.max_hold, costs=costs)
            pt.run_live(poll_seconds=args.poll_seconds, max_iters=args.max_iters)
            print(pt.stats().summary)
            return 0
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
