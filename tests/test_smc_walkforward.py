import pandas as pd

from dhan_optionchain.smc.candles import generate_mock_candles
from dhan_optionchain.smc.signals import SignalConfig
from dhan_optionchain.smc.walkforward import walk_forward


def _long_series(n=2000, seed=7):
    return generate_mock_candles(n=n, seed=seed)


def test_walkforward_runs_and_is_out_of_sample():
    df = _long_series()
    cfg = SignalConfig(min_rr=2.0, min_confluence=4.0, require_killzone=False)
    wf = walk_forward(df, base_cfg=cfg, train_bars=500, test_bars=200,
                      objective="expectancy", max_hold=20)
    assert len(wf.folds) >= 2
    # every fold's test window starts at/after its training window start (no rewind)
    for f in wf.folds:
        assert f.test_start_ts >= f.train_start_ts
        assert f.test_end_ts >= f.test_start_ts
    assert 0 <= wf.oos.win_rate <= 100


def test_walkforward_oos_trades_within_test_windows():
    df = _long_series(n=2500, seed=3)
    cfg = SignalConfig(min_rr=1.5, min_confluence=4.0, require_killzone=False)
    wf = walk_forward(df, base_cfg=cfg, train_bars=600, test_bars=200, max_hold=20)
    # each OOS trade entry must fall within some fold's test window
    for f in wf.folds:
        for t in f.oos.trades:
            assert f.test_start_ts <= t.signal.ts <= f.test_end_ts
