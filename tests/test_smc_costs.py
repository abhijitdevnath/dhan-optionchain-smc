import os

from dhan_optionchain.smc.candles import generate_mock_candles
from dhan_optionchain.smc.costs import CONSERVATIVE, CostModel
from dhan_optionchain.smc.engine import EngineConfig, ScalpEngine
from dhan_optionchain.smc.papertrade import (PaperPosition, PaperTradeLog,
                                             PaperTrader)
from dhan_optionchain.smc.signals import SignalConfig


def test_slippage_direction():
    c = CostModel(slippage_bps=10.0, slippage_ticks=0.0)
    # buy fills higher, sell fills lower
    assert c.slip(100.0, "buy") > 100.0
    assert c.slip(100.0, "sell") < 100.0
    # 10 bps of 100 = 0.10
    assert abs(c.slip(100.0, "buy") - 100.10) < 1e-9
    assert abs(c.slip(100.0, "sell") - 99.90) < 1e-9


def test_brokerage_is_capped_min():
    c = CostModel(brokerage_flat=20.0, brokerage_pct=0.0003)
    # small turnover -> pct is the smaller of the two
    assert c.order_brokerage(10_000) == min(20.0, 0.0003 * 10_000)
    # large turnover -> flat 20 wins
    assert c.order_brokerage(1_000_000) == 20.0


def test_round_trip_charges_components():
    c = CostModel()
    legs = [("buy", 100.0, 75), ("sell", 120.0, 75)]
    br = c.round_trip(legs)
    # STT only on sell side
    assert br["stt"] > 0
    assert abs(br["stt"] - c.stt_sell_pct * 120.0 * 75) < 1e-6
    # stamp only on buy side (rounded to 2dp in the breakdown)
    assert abs(br["stamp"] - c.stamp_buy_pct * 100.0 * 75) < 0.01
    # total is the sum of components
    expected = br["brokerage"] + br["stt"] + br["exchange"] + br["sebi"] + br["gst"] + br["stamp"]
    assert abs(br["total"] - round(expected, 2)) < 0.02


def test_position_net_less_than_gross_for_winner():
    # a winning long option position; net must be below gross once costs apply
    p = PaperPosition(
        pos_id=1, ts_open="t0", direction="bull", entry=100.0, stop=98.0,
        target=106.0, tp1_price=101.5, tp1_size=0.0, move_to_be=False,
        option_type="CE", strike=25000, option_entry=120.0, option_stop=100.0,
        lot_size=75, lots=1,
    )
    p.update(high=106.5, low=100.5, ts="t1")  # straight to target
    assert p.outcome == "win"
    cb = p.cost_breakdown(CostModel())
    assert cb["gross"] > 0
    assert cb["net"] < cb["gross"]
    assert cb["charges"] > 0
    assert cb["slippage"] > 0


def test_costs_reduce_paper_pnl(tmp_path):
    cfg = EngineConfig(
        signal=SignalConfig(min_rr=1.5, min_confluence=4.0, require_killzone=False),
        use_htf_bias=False,
    )
    eng = ScalpEngine(cfg, mock=True)
    # find a session that produces trades
    chosen = None
    for seed in range(1, 80):
        df = generate_mock_candles(n=375, seed=seed)
        probe = PaperTrader(eng, PaperTradeLog(str(tmp_path / "p.jsonl")),
                            max_hold=20, costs=None)
        probe.replay(df)
        if probe.closed:
            chosen = df
            break
    assert chosen is not None

    gross_trader = PaperTrader(eng, PaperTradeLog(str(tmp_path / "g.jsonl")),
                               max_hold=20, costs=None)
    g = gross_trader.replay(chosen)
    net_trader = PaperTrader(eng, PaperTradeLog(str(tmp_path / "n.jsonl")),
                             max_hold=20, costs=CONSERVATIVE)
    n = net_trader.replay(chosen)

    assert g.n_closed == n.n_closed
    # win rate (R-based) is unchanged by costs; net cash PnL must be <= gross
    assert g.win_rate == n.win_rate
    assert n.net_pnl <= n.gross_pnl
    assert (n.charges + n.slippage) > 0
