"""End-to-end orchestration: fetch -> enrich -> score -> analyse -> persist.

`generate_option_premium` is the single high-level entry point. It works against
the live Dhan API when credentials are present, or against the synthetic
generator (``mock=True``) so the system is runnable out-of-the-box.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

import pandas as pd

from .analytics import compute_analytics
from .chain import build_chain
from .client import DhanClient
from .config import Settings, Underlying, get_underlying
from .mock import generate_mock_chain
from .snapshot import append_timeseries, save_chain
from .tradability import TradabilityConfig, score_tradability


@dataclass
class PremiumResult:
    """Container for one underlying+expiry generation run."""

    underlying: str
    expiry: str
    spot: float
    chain: pd.DataFrame                 # full enriched + scored chain
    tradable: pd.DataFrame              # filtered to tradable rows
    analytics: dict
    saved_paths: dict = field(default_factory=dict)

    @property
    def summary(self) -> str:
        a = self.analytics
        lines = [
            f"{self.underlying}  expiry={self.expiry}  spot={self.spot}",
            f"  strikes={a.get('n_strikes')}  tradable_rows={len(self.tradable)}/{len(self.chain)}",
            f"  ATM={a.get('atm_strike')}  straddle={a.get('atm_straddle')}"
            f"  expected_move={a.get('expected_move_pct')}%",
            f"  PCR(OI)={a.get('pcr_oi')}  PCR(Vol)={a.get('pcr_volume')}"
            f"  max_pain={a.get('max_pain')}",
            f"  support(maxPE_OI)={a.get('max_pe_oi_strike')}"
            f"  resistance(maxCE_OI)={a.get('max_ce_oi_strike')}",
            f"  ATM_IV={a.get('atm_iv')}  IV_skew={a.get('iv_skew')}"
            f"  synth_fwd={a.get('synthetic_forward')}",
        ]
        return "\n".join(lines)


def _resolve_expiry(client: Optional[DhanClient], u: Underlying,
                    expiry: Optional[str], mock: bool) -> str:
    if expiry:
        return expiry
    if mock or client is None:
        # default to the next Thursday-ish weekly expiry placeholder
        return datetime.now(timezone.utc).date().isoformat()
    expiries = client.expiry_list(u.security_id, u.underlying_seg)
    if not expiries:
        raise RuntimeError(f"No active expiries returned for {u.key}")
    return expiries[0]


def generate_option_premium(
    underlying: str,
    *,
    expiry: Optional[str] = None,
    settings: Optional[Settings] = None,
    tradability: Optional[TradabilityConfig] = None,
    mock: bool = False,
    out_dir: Optional[str] = None,
    fmt: str = "csv",
    mock_spot: float = 25650.0,
    top_n_per_side: Optional[int] = None,
) -> PremiumResult:
    """Generate clean, tradable option-premium data for one underlying+expiry."""
    settings = settings or Settings.from_env()
    u = get_underlying(underlying)

    client: Optional[DhanClient] = None
    if not mock:
        client = DhanClient(settings)

    resolved_expiry = _resolve_expiry(client, u, expiry, mock)

    if mock:
        raw = generate_mock_chain(spot=mock_spot, strike_step=u.strike_step)
    else:
        raw = client.option_chain(u.security_id, u.underlying_seg, resolved_expiry)

    chain = build_chain(
        raw,
        underlying=u.key,
        segment=u.underlying_seg,
        expiry=resolved_expiry,
        lot_size=u.lot_size,
    )
    scored = score_tradability(chain, tradability)
    tradable = scored[scored["tradable"]].copy() if not scored.empty else scored
    if top_n_per_side and not tradable.empty:
        tradable = (
            tradable.sort_values("quality_score", ascending=False)
            .groupby("option_type", group_keys=False)
            .head(top_n_per_side)
            .sort_values(["strike", "option_type"], ignore_index=True)
        )

    analytics = compute_analytics(scored)

    saved: dict = {}
    if out_dir and not scored.empty:
        saved = save_chain(
            scored, out_dir, underlying=u.key, expiry=resolved_expiry,
            fmt=fmt, analytics=analytics,
        )
        append_timeseries(scored, out_dir, u.key)

    spot = float(scored["spot"].iloc[0]) if not scored.empty else 0.0
    return PremiumResult(
        underlying=u.key,
        expiry=resolved_expiry,
        spot=spot,
        chain=scored,
        tradable=tradable,
        analytics=analytics,
        saved_paths=saved,
    )


def generate_many(
    underlyings: List[str],
    **kwargs,
) -> List[PremiumResult]:
    """Generate premium data for multiple underlyings sequentially.

    The client's internal rate limiter spaces live requests safely.
    """
    return [generate_option_premium(u, **kwargs) for u in underlyings]
