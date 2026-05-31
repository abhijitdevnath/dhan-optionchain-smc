"""Command-line interface: ``python -m dhan_optionchain ...`` / ``dhan-oc``."""

from __future__ import annotations

import argparse
import sys
from typing import List

import pandas as pd

from .config import INDEX_REGISTRY, Settings
from .pipeline import generate_option_premium
from .tradability import TradabilityConfig

pd.set_option("display.max_rows", 200)
pd.set_option("display.width", 220)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dhan-oc",
        description="Generate tradable option-premium data for Indian indices via Dhan.",
    )
    p.add_argument("underlying", nargs="?", default="NIFTY",
                   help=f"Index key. One of: {', '.join(sorted(INDEX_REGISTRY))}")
    p.add_argument("--expiry", help="Expiry YYYY-MM-DD (default: nearest active).")
    p.add_argument("--mock", action="store_true",
                   help="Use the synthetic generator (no Dhan credentials needed).")
    p.add_argument("--mock-spot", type=float, default=25650.0,
                   help="Spot price for mock mode.")
    p.add_argument("--out-dir", help="Directory to persist snapshots into.")
    p.add_argument("--fmt", choices=["csv", "parquet"], default="csv",
                   help="Snapshot format when --out-dir is set.")
    p.add_argument("--list-expiries", action="store_true",
                   help="Only print active expiries for the underlying and exit.")
    p.add_argument("--top", type=int, default=None,
                   help="Show only the top N tradable strikes per side.")
    # Tradability thresholds
    p.add_argument("--min-oi", type=int, default=0)
    p.add_argument("--min-volume", type=int, default=0)
    p.add_argument("--max-spread-pct", type=float, default=5.0)
    p.add_argument("--max-dist-pct", type=float, default=15.0)
    p.add_argument("--full", action="store_true",
                   help="Print the full enriched chain instead of just tradable rows.")
    return p


def main(argv: List[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.list_expiries:
        if args.mock:
            print("Mock mode has no real expiries.")
            return 0
        from .client import DhanClient
        from .config import get_underlying

        u = get_underlying(args.underlying)
        client = DhanClient(Settings.from_env())
        for e in client.expiry_list(u.security_id, u.underlying_seg):
            print(e)
        return 0

    cfg = TradabilityConfig(
        min_oi=args.min_oi,
        min_volume=args.min_volume,
        max_spread_pct=args.max_spread_pct,
        max_dist_pct=args.max_dist_pct,
    )

    try:
        result = generate_option_premium(
            args.underlying,
            expiry=args.expiry,
            mock=args.mock,
            mock_spot=args.mock_spot,
            out_dir=args.out_dir,
            fmt=args.fmt,
            tradability=cfg,
            top_n_per_side=args.top,
        )
    except Exception as exc:  # surfacing a clean message to the CLI user
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("=" * 72)
    print(result.summary)
    print("=" * 72)

    cols = [
        "strike", "option_type", "moneyness", "ltp_or_mid", "bid", "ask",
        "spread_pct", "iv", "delta", "oi", "volume", "premium_per_lot",
        "quality_score", "liquidity_tier", "tradable",
    ]
    table = (result.chain if args.full else result.tradable).copy()
    if table.empty:
        print("No rows to display (try relaxing filters or --full).")
        return 0
    table["ltp_or_mid"] = table["mid"]
    show = [c for c in cols if c in table.columns]
    print(table[show].to_string(index=False))

    if result.saved_paths:
        print("\nSaved:")
        for k, v in result.saved_paths.items():
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
