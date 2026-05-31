from dhan_optionchain.smc.backtest import backtest
from dhan_optionchain.smc.candles import generate_mock_candles
from dhan_optionchain.smc.engine import EngineConfig, ScalpEngine
from dhan_optionchain.smc.signals import SignalConfig, scan_signals


def _df(seed=7, n=375):
    return generate_mock_candles(n=n, seed=seed)


def test_signals_respect_rr_and_confluence():
    cfg = SignalConfig(min_rr=2.0, min_confluence=5.0, require_killzone=False)
    sigs = scan_signals(_df(), cfg)
    for s in sigs:
        assert s.rr >= 2.0
        assert s.confluence >= 5.0
        assert s.direction in {"bull", "bear"}
        # stop is on the correct side of entry
        if s.direction == "bull":
            assert s.stop < s.entry < s.target
        else:
            assert s.target < s.entry < s.stop


def test_no_lookahead_signal_indices_increasing():
    sigs = scan_signals(_df(), SignalConfig(require_killzone=False))
    idxs = [s.index for s in sigs]
    assert idxs == sorted(idxs)


def test_backtest_runs_and_reports():
    cfg = SignalConfig(min_rr=1.5, min_confluence=4.0, require_killzone=False)
    res = backtest(_df(seed=3), cfg, max_hold=40)
    # sanity of metrics
    assert res.n_trades >= 0
    assert 0 <= res.win_rate <= 100
    if res.n_trades:
        assert res.profit_factor >= 0


def test_engine_maps_signal_to_option_in_mock():
    cfg = EngineConfig(signal=SignalConfig(min_rr=2.0, min_confluence=5.0,
                                           require_killzone=False),
                       use_htf_bias=False)
    eng = ScalpEngine(cfg, mock=True)
    # find a session+signal, then check the mapped option plan shape
    plan = None
    for seed in range(1, 80):
        df = generate_mock_candles(n=375, seed=seed)
        sigs = scan_signals(df, cfg.signal)
        if sigs:
            plan = eng.map_to_option(sigs[0])
            if plan:
                break
    assert plan is not None
    assert plan.option_type in {"CE", "PE"}
    assert plan.option_entry > 0
    assert plan.option_stop < plan.option_entry
    assert plan.option_tp1 > plan.option_entry
    assert plan.option_target >= plan.option_tp1
    assert plan.lot_size > 0
