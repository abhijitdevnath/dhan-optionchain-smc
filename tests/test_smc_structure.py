import pandas as pd

from dhan_optionchain.smc.candles import generate_mock_candles
from dhan_optionchain.smc.structure import find_swings, market_structure


def _df():
    return generate_mock_candles(n=300, seed=11)


def test_swings_detected():
    sw = find_swings(_df(), strength=2)
    assert len(sw) > 5
    assert {s.kind for s in sw} == {"high", "low"}


def test_swings_are_local_extremes():
    df = _df()
    sw = find_swings(df, strength=2)
    highs = df["high"].to_numpy()
    for s in sw:
        if s.kind == "high":
            lo = max(0, s.index - 2)
            assert highs[s.index] == max(highs[lo:s.index + 3])


def test_structure_events_have_types():
    state = market_structure(_df(), strength=2)
    kinds = {e.kind for e in state.events}
    assert kinds.issubset({"BOS", "CHOCH"})
    assert state.trend in {"bull", "bear", None}


def test_handcrafted_choch():
    # build an uptrend then a clear lower-low break -> CHoCH bear
    rows = []
    seq = [100, 102, 101, 104, 103, 106, 105, 108, 104, 100, 95]
    for i, c in enumerate(seq):
        rows.append({"ts": pd.Timestamp("2024-10-31", tz="UTC") + pd.Timedelta(minutes=i),
                     "open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 100})
    df = pd.DataFrame(rows)
    state = market_structure(df, strength=1)
    assert any(e.direction == "bear" for e in state.events)
