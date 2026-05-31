"""Tradability filtering and scoring.

"Tradable" option data means strikes that can realistically be entered and
exited at a fair price. We grade each contract on liquidity (open interest +
volume), execution cost (bid/ask spread), two-sided quote availability, and
proximity to the money, then combine them into a 0-100 quality score and a
liquidity tier (A/B/C/D). Callers can filter to only the rows worth trading.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class TradabilityConfig:
    """Thresholds and weights for the tradability model."""

    min_oi: int = 0                  # absolute floor on open interest
    min_volume: int = 0              # absolute floor on day volume
    max_spread_pct: float = 5.0      # reject quotes wider than this (% of mid)
    require_two_sided: bool = True   # require both bid and ask > 0
    max_dist_pct: float = 15.0       # ignore strikes further than this from spot

    # Score weights (should sum to ~1.0).
    w_oi: float = 0.35
    w_volume: float = 0.30
    w_spread: float = 0.25
    w_proximity: float = 0.10


def _minmax(series: pd.Series) -> pd.Series:
    s = series.astype(float).fillna(0.0)
    lo, hi = s.min(), s.max()
    if hi <= lo:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - lo) / (hi - lo)


def score_tradability(df: pd.DataFrame, cfg: TradabilityConfig | None = None) -> pd.DataFrame:
    """Add `tradable`, `quality_score` and `liquidity_tier` columns.

    The input is the long DataFrame produced by :func:`chain.build_chain`.
    A copy is returned; the original is not mutated.
    """
    cfg = cfg or TradabilityConfig()
    if df.empty:
        return df.copy()

    out = df.copy()

    # Log-scale OI/volume so a few mega-strikes don't flatten everything else.
    log_oi = np.log1p(out["oi"].clip(lower=0))
    log_vol = np.log1p(out["volume"].clip(lower=0))
    oi_n = _minmax(log_oi)
    vol_n = _minmax(log_vol)

    # Tighter spread -> higher score. Missing spreads score 0.
    spread_pct = out["spread_pct"].astype(float)
    spread_score = (1.0 - (spread_pct / cfg.max_spread_pct)).clip(lower=0.0, upper=1.0)
    spread_score = spread_score.fillna(0.0)

    # Closer to spot -> higher score (linear decay to max_dist_pct).
    dist = out["dist_pct"].abs().astype(float)
    proximity = (1.0 - (dist / cfg.max_dist_pct)).clip(lower=0.0, upper=1.0).fillna(0.0)

    score = (
        cfg.w_oi * oi_n
        + cfg.w_volume * vol_n
        + cfg.w_spread * spread_score
        + cfg.w_proximity * proximity
    )
    out["quality_score"] = (score * 100).round(2)

    # Hard tradability gate.
    two_sided = (out["bid"] > 0) & (out["ask"] > 0)
    tradable = (
        (out["oi"] >= cfg.min_oi)
        & (out["volume"] >= cfg.min_volume)
        & (dist <= cfg.max_dist_pct)
    )
    if cfg.require_two_sided:
        tradable &= two_sided
    # Only apply spread gate where a spread exists.
    spread_ok = spread_pct.isna() | (spread_pct <= cfg.max_spread_pct)
    tradable &= spread_ok
    out["tradable"] = tradable

    out["liquidity_tier"] = pd.cut(
        out["quality_score"],
        bins=[-0.1, 25, 50, 75, 100.1],
        labels=["D", "C", "B", "A"],
    ).astype("string")

    return out


def filter_tradable(df: pd.DataFrame, cfg: TradabilityConfig | None = None,
                    top_n_per_side: int | None = None) -> pd.DataFrame:
    """Return only tradable rows, optionally the best N per CE/PE by score."""
    scored = score_tradability(df, cfg)
    if scored.empty:
        return scored
    keep = scored[scored["tradable"]].copy()
    if top_n_per_side:
        keep = (
            keep.sort_values("quality_score", ascending=False)
            .groupby("option_type", group_keys=False)
            .head(top_n_per_side)
            .sort_values(["strike", "option_type"], ignore_index=True)
        )
    return keep
