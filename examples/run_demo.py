"""Demo: generate tradable option-premium data without any Dhan credentials.

Run:  python examples/run_demo.py
"""

from dhan_optionchain import generate_option_premium
from dhan_optionchain.tradability import TradabilityConfig


def main() -> None:
    cfg = TradabilityConfig(min_oi=50_000, min_volume=100_000, max_spread_pct=3.0,
                            max_dist_pct=8.0)

    result = generate_option_premium(
        "NIFTY",
        mock=True,           # flip to False once DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN are set
        mock_spot=25650.0,
        tradability=cfg,
        top_n_per_side=8,
    )

    print(result.summary)
    print("\nTop tradable strikes:")
    cols = ["strike", "option_type", "moneyness", "mid", "bid", "ask",
            "spread_pct", "iv", "delta", "oi", "volume",
            "premium_per_lot", "quality_score", "liquidity_tier"]
    print(result.tradable[cols].to_string(index=False))


if __name__ == "__main__":
    main()
