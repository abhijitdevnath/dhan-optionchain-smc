from dhan_optionchain.chain import build_chain
from dhan_optionchain.mock import generate_mock_chain
from dhan_optionchain.tradability import (TradabilityConfig, filter_tradable,
                                          score_tradability)


def _chain():
    raw = generate_mock_chain(spot=25650.0, strike_step=50.0,
                              n_strikes_each_side=20, seed=7)
    return build_chain(raw, underlying="NIFTY", segment="IDX_I",
                       expiry="2024-10-31", lot_size=75)


def test_scores_in_range():
    scored = score_tradability(_chain())
    assert scored["quality_score"].between(0, 100).all()
    assert set(scored["liquidity_tier"].dropna().unique()).issubset({"A", "B", "C", "D"})


def test_distance_filter_excludes_far_strikes():
    cfg = TradabilityConfig(max_dist_pct=3.0)
    scored = score_tradability(_chain(), cfg)
    far = scored[scored["dist_pct"].abs() > 3.0]
    assert not far["tradable"].any()


def test_filter_top_n_per_side():
    cfg = TradabilityConfig(min_oi=10_000, max_spread_pct=10.0, max_dist_pct=10.0)
    keep = filter_tradable(_chain(), cfg, top_n_per_side=5)
    assert (keep.groupby("option_type").size() <= 5).all()


def test_atm_is_high_quality():
    scored = score_tradability(_chain())
    atm = scored[scored["is_atm"]]
    # ATM strikes should be among the better-scored, tradable contracts
    assert atm["tradable"].all()
    assert atm["quality_score"].mean() > scored["quality_score"].median()
