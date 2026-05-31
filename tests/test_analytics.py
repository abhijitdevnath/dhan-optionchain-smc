from dhan_optionchain.analytics import compute_analytics, max_pain
from dhan_optionchain.chain import build_chain
from dhan_optionchain.mock import generate_mock_chain


def _chain(spot=25650.0):
    raw = generate_mock_chain(spot=spot, strike_step=50.0,
                              n_strikes_each_side=25, seed=3)
    return build_chain(raw, underlying="NIFTY", segment="IDX_I",
                       expiry="2024-10-31", lot_size=75)


def test_analytics_keys_present():
    a = compute_analytics(_chain())
    for key in ["spot", "atm_strike", "atm_straddle", "pcr_oi",
                "max_pain", "expected_move_pct", "synthetic_forward"]:
        assert key in a


def test_atm_strike_close_to_spot():
    a = compute_analytics(_chain(spot=25640.0))
    assert abs(a["atm_strike"] - 25640.0) <= 50.0


def test_max_pain_is_a_strike():
    df = _chain()
    mp = max_pain(df)
    assert mp in set(df["strike"].unique())


def test_expected_move_positive():
    a = compute_analytics(_chain())
    assert a["expected_move_pct"] > 0
    assert a["atm_straddle"] > 0


def test_pcr_reasonable():
    a = compute_analytics(_chain())
    assert 0.1 < a["pcr_oi"] < 10
