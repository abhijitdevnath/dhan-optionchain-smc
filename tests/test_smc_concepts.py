import pandas as pd

from dhan_optionchain.smc.candles import generate_mock_candles
from dhan_optionchain.smc.concepts import (dealing_range, detect_sweep,
                                           find_fvgs, find_liquidity_pools,
                                           find_order_blocks, premium_discount)


def _df():
    return generate_mock_candles(n=300, seed=5)


def test_bullish_fvg_detected_handcrafted():
    # candle0 high=10, candle1 jumps, candle2 low=12 > candle0 high -> bull FVG
    rows = [
        {"open": 9, "high": 10, "low": 8, "close": 9.5},
        {"open": 10, "high": 14, "low": 10, "close": 13},
        {"open": 13, "high": 16, "low": 12, "close": 15},
    ]
    for i, r in enumerate(rows):
        r["ts"] = pd.Timestamp("2024-10-31", tz="UTC") + pd.Timedelta(minutes=i)
        r["volume"] = 100
    df = pd.DataFrame(rows)
    fvgs = find_fvgs(df)
    assert any(f.direction == "bull" and f.bottom == 10 and f.top == 12 for f in fvgs)


def test_order_blocks_have_direction():
    obs = find_order_blocks(_df())
    assert all(o.direction in {"bull", "bear"} for o in obs)


def test_liquidity_pools_sides():
    pools = find_liquidity_pools(_df())
    assert {p.side for p in pools}.issubset({"BSL", "SSL"})


def test_premium_discount_zones():
    info = premium_discount(20, 0, 100)
    assert info["zone"] == "discount"
    info = premium_discount(80, 0, 100)
    assert info["zone"] == "premium"
    assert info["ote_long"][0] < info["ote_long"][1]


def test_sweep_detection_handcrafted():
    # swing low at index1 (90); later candle pierces to 88 but closes at 95 -> bull sweep
    rows = [
        {"open": 100, "high": 101, "low": 100, "close": 100},
        {"open": 100, "high": 101, "low": 90, "close": 100},   # swing low @ 90
        {"open": 100, "high": 102, "low": 99, "close": 101},
        {"open": 101, "high": 103, "low": 100, "close": 102},
        {"open": 102, "high": 103, "low": 88, "close": 95},     # sweep + close back above
    ]
    for i, r in enumerate(rows):
        r["ts"] = pd.Timestamp("2024-10-31", tz="UTC") + pd.Timedelta(minutes=i)
        r["volume"] = 100
    df = pd.DataFrame(rows)
    pools = find_liquidity_pools(df, strength=1)
    sweep = detect_sweep(df, 4, pools)
    assert sweep is not None and sweep.direction == "bull"
