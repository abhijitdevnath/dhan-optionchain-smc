import pandas as pd

from dhan_optionchain.smc.candles import generate_mock_candles, resample_ohlc
from dhan_optionchain.smc.signals import SignalConfig
from dhan_optionchain.smc.strategies import (STRATEGY_REGISTRY, CrtStrategy,
                                             TurtleSoupStrategy,
                                             build_strategies, scan_strategies)


def _ts(utc_str):
    return pd.Timestamp(utc_str, tz="UTC")


def test_registry_and_builder():
    assert set(STRATEGY_REGISTRY) == {"pullback", "turtle_soup", "crt"}
    assert len(build_strategies("all")) == 3
    assert [type(s).name for s in build_strategies(["crt"])] == ["crt"]


def test_scan_all_runs_on_mock():
    df = generate_mock_candles(n=400, seed=7)
    htf = resample_ohlc(df, "60min")
    cfg = SignalConfig(min_rr=2.0, min_confluence=4.0, require_killzone=False)
    sigs = scan_strategies(df, cfg, "all", htf_df=htf, use_bias=False)
    for s in sigs:
        assert s.strategy in STRATEGY_REGISTRY
        if s.direction == "bull":
            assert s.stop < s.entry < s.target
        else:
            assert s.target < s.entry < s.stop


def test_crt_handcrafted_bull():
    # prior HTF candle defines range [100,110]; current-bucket LTF sweeps 100 and reclaims
    range_df = pd.DataFrame([
        {"ts": _ts("2024-10-31 03:45:00"), "open": 105, "high": 110, "low": 100,
         "close": 108, "volume": 1},
        {"ts": _ts("2024-10-31 04:45:00"), "open": 105, "high": 106, "low": 104,
         "close": 105, "volume": 1},
    ])
    rows = []
    seq = [(105, 106, 104, 105), (105, 106, 104, 105), (104, 105, 99, 101),
           (101, 103, 100, 102), (102, 104, 101, 103), (103, 105, 102, 104)]
    for k, (o, h, l, c) in enumerate(seq):
        rows.append({"ts": _ts("2024-10-31 04:45:00") + pd.Timedelta(minutes=k),
                     "open": o, "high": h, "low": l, "close": c, "volume": 100})
    ltf = pd.DataFrame(rows)
    cfg = SignalConfig(min_rr=2.0, min_confluence=3.0, require_killzone=False)
    sigs = CrtStrategy().generate(
        ltf,
        __import__("dhan_optionchain.smc.strategies", fromlist=["StrategyContext"])
        .StrategyContext(ltf, range_df, use_bias=False, swing_strength=2),
        cfg,
    )
    bull = [s for s in sigs if s.direction == "bull"]
    assert bull, "expected a bullish CRT reclaim signal"
    s = bull[0]
    assert s.strategy == "crt"
    assert abs(s.target - 110.0) < 1e-6
    assert s.stop < s.entry < s.target


def test_turtle_soup_handcrafted_bull():
    # Day 1 sets PDL=100 / PDH=110; Day 2 wicks below 100 and reclaims -> bull
    rows = []
    # day 1 (IST 2024-10-31): UTC ~04:00 = 09:30 IST
    d1 = _ts("2024-10-31 04:00:00")
    for k, (o, h, l, c) in enumerate([(105, 110, 100, 108), (108, 109, 103, 105),
                                      (105, 107, 101, 106)]):
        rows.append({"ts": d1 + pd.Timedelta(minutes=k), "open": o, "high": h,
                     "low": l, "close": c, "volume": 100})
    # day 2 (IST 2024-11-01)
    d2 = _ts("2024-11-01 04:00:00")
    for k, (o, h, l, c) in enumerate([(104, 106, 103, 105), (105, 106, 98, 101),
                                      (101, 104, 100, 103), (103, 105, 102, 104)]):
        rows.append({"ts": d2 + pd.Timedelta(minutes=k), "open": o, "high": h,
                     "low": l, "close": c, "volume": 100})
    ltf = pd.DataFrame(rows)
    cfg = SignalConfig(min_rr=2.0, min_confluence=3.0, require_killzone=False)
    from dhan_optionchain.smc.strategies import StrategyContext
    ctx = StrategyContext(ltf, None, use_bias=False, swing_strength=2)
    sigs = TurtleSoupStrategy().generate(ltf, ctx, cfg)
    bull = [s for s in sigs if s.direction == "bull"]
    assert bull, "expected a bullish turtle-soup reversal"
    assert bull[0].strategy == "turtle_soup"
    assert bull[0].stop < bull[0].entry < bull[0].target
