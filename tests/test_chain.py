from dhan_optionchain.chain import build_chain
from dhan_optionchain.mock import generate_mock_chain


def _chain():
    raw = generate_mock_chain(spot=25650.0, strike_step=50.0,
                              n_strikes_each_side=10, seed=1)
    return build_chain(raw, underlying="NIFTY", segment="IDX_I",
                       expiry="2024-10-31", lot_size=75)


def test_chain_has_both_sides_per_strike():
    df = _chain()
    assert not df.empty
    counts = df.groupby("strike")["option_type"].nunique()
    assert (counts == 2).all()  # CE + PE for every strike


def test_mid_and_spread_consistency():
    df = _chain()
    sub = df[(df["bid"] > 0) & (df["ask"] > 0)]
    # mid is between bid and ask
    assert (sub["mid"] >= sub["bid"] - 1e-6).all()
    assert (sub["mid"] <= sub["ask"] + 1e-6).all()
    # spread is non-negative
    assert (sub["spread"] >= -1e-9).all()


def test_premium_per_lot_uses_lot_size():
    df = _chain()
    row = df.iloc[0]
    assert abs(row["premium_per_lot"] - row["mid"] * row["lot_size"]) < 0.5


def test_atm_flag_unique_per_side():
    df = _chain()
    atm = df[df["is_atm"]]
    # exactly one ATM strike -> two rows (CE + PE)
    assert atm["strike"].nunique() == 1
    assert len(atm) == 2


def test_call_intrinsic_value():
    df = _chain()
    spot = df["spot"].iloc[0]
    ce = df[(df["option_type"] == "CE")]
    deep_itm = ce[ce["strike"] < spot - 200]
    assert (deep_itm["intrinsic"] > 0).all()
