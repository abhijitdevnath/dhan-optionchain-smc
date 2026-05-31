import os

import pandas as pd

from dhan_optionchain.smc.candles import generate_mock_candles
from dhan_optionchain.smc.engine import EngineConfig, ScalpEngine
from dhan_optionchain.smc.papertrade import (PaperPosition, PaperTradeLog,
                                             PaperTrader)
from dhan_optionchain.smc.signals import SignalConfig


def _pos(**kw):
    base = dict(
        pos_id=1, ts_open="t0", direction="bull", entry=100.0, stop=98.0,
        target=106.0, tp1_price=101.5, tp1_size=0.5, move_to_be=True,
        option_type="CE", strike=25000, option_entry=120.0, option_stop=100.0,
        lot_size=75, lots=1,
    )
    base.update(kw)
    return PaperPosition(**base)


def test_position_full_stop_is_loss():
    p = _pos()
    p.update(high=100.5, low=97.5, ts="t1")  # low pierces stop 98
    assert p.state == "closed" and p.outcome == "loss"
    assert p.realised_r < 0


def test_position_tp1_then_breakeven_is_win():
    p = _pos()
    # candle1 hits TP1 (101.5) -> partial + stop to BE(100)
    p.update(high=102.0, low=100.2, ts="t1")
    assert p.tp1_done and p.state == "partial"
    # candle2 dips to BE stop (100) -> closes; realised from the TP1 partial only
    p.update(high=100.5, low=99.9, ts="t2")
    assert p.state == "closed"
    assert p.realised_r > 0           # locked-in TP1 gain
    assert p.outcome == "win"


def test_position_runner_to_target_is_win():
    p = _pos()
    p.update(high=102.0, low=100.2, ts="t1")   # TP1
    p.update(high=106.5, low=101.0, ts="t2")   # target
    assert p.state == "closed" and p.outcome == "win"
    assert p.realised_r > 1.0


def test_paper_replay_writes_log_and_stats(tmp_path):
    log_path = tmp_path / "trades.jsonl"
    log = PaperTradeLog(str(log_path))
    cfg = EngineConfig(
        signal=SignalConfig(min_rr=1.5, min_confluence=4.0, require_killzone=False),
        use_htf_bias=False,
    )
    eng = ScalpEngine(cfg, mock=True)
    # find a session that produces at least one paper trade
    pt = None
    for seed in range(1, 60):
        pt = PaperTrader(eng, PaperTradeLog(str(log_path)), max_hold=20)
        df = generate_mock_candles(n=375, seed=seed)
        stats = pt.replay(df)
        if pt.closed:
            break
    assert os.path.exists(log_path)
    assert stats.n_closed == len(pt.closed)
    assert pt.closed, "expected at least one paper trade across sampled sessions"
    assert 0 <= stats.win_rate <= 100
    closes = [r for r in pt.log.load() if r.get("kind") == "close"]
    assert len(closes) >= stats.n_closed  # log accumulates across the loop
