"""Demo: SMC/ICT scalping engine on synthetic data (no Dhan credentials).

Shows (1) a sample option trade plan from a detected setup, and (2) an aggregate
backtest across many synthetic sessions with the scale-out exit model.

Run:  python examples/run_smc_demo.py
"""

from dhan_optionchain.smc.backtest import BacktestResult, backtest
from dhan_optionchain.smc.candles import (generate_mock_candles,
                                          generate_mock_sessions)
from dhan_optionchain.smc.engine import EngineConfig, ScalpEngine
from dhan_optionchain.smc.signals import SignalConfig, scan_signals


def show_sample_plan() -> None:
    cfg = EngineConfig(
        signal=SignalConfig(min_rr=2.5, min_confluence=5.0, require_killzone=False),
        use_htf_bias=False,
    )
    eng = ScalpEngine(cfg, mock=True)
    for seed in range(1, 60):
        df = generate_mock_candles(n=375, seed=seed)
        sigs = scan_signals(df, cfg.signal)
        if sigs:
            plan = eng.map_to_option(sigs[0])
            if plan:
                print("Sample trade plan (mock):")
                print(plan.summary)
                return
    print("No setup found in sampled sessions.")


def run_backtest() -> None:
    cfg = SignalConfig(min_rr=2.5, min_confluence=5.0, require_killzone=False)
    agg = BacktestResult()
    for df in generate_mock_sessions(n_sessions=80, seed=7):
        r = backtest(df, cfg, max_hold=40, tp1_r=0.75, tp1_size=0.5, move_to_be=True)
        agg.n_signals += r.n_signals
        agg.trades.extend(r.trades)
    print("\nAggregate backtest (80 synthetic sessions, TP1=0.75R/50% + breakeven):")
    print(" ", agg.summary)
    print("\n  NOTE: numbers above come from SYNTHETIC data that intentionally")
    print("  contains SMC patterns. Real-market results will differ -- validate")
    print("  on real Dhan intraday history and forward-test before trading.")


if __name__ == "__main__":
    show_sample_plan()
    run_backtest()
