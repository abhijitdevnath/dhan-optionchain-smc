"""Configuration: underlying registry, segments, and runtime settings.

The security IDs below are the well-known Dhan IDs for the major Indian index
underlyings. They are provided as a convenience/fallback. The *source of truth*
is the Dhan instrument master (see :mod:`dhan_optionchain.instruments`), which can
resolve IDs, lot sizes and strike steps dynamically so the system keeps working
even when the exchange revises lot sizes or adds new underlyings.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional


class Segment(str, Enum):
    """Dhan exchange-segment enum (subset relevant to options underlyings)."""

    IDX_I = "IDX_I"          # Index (NIFTY, BANKNIFTY, SENSEX, ...)
    NSE_FNO = "NSE_FNO"      # NSE Futures & Options (stock options underlyings)
    BSE_FNO = "BSE_FNO"      # BSE Futures & Options
    MCX_COMM = "MCX_COMM"    # MCX Commodity


@dataclass(frozen=True)
class Underlying:
    """A tradable underlying instrument for which an option chain exists."""

    key: str                 # short key, e.g. "NIFTY"
    name: str                # display name
    security_id: int         # Dhan security id of the underlying
    segment: Segment         # exchange & segment of the underlying
    strike_step: float       # nominal gap between adjacent strikes
    lot_size: int            # contract multiplier (premium per lot = price * lot)

    @property
    def underlying_seg(self) -> str:
        return self.segment.value


# Convenience registry of the most-traded Indian index underlyings.
# NOTE: lot sizes change periodically; treat these as defaults and prefer
# resolving from the instrument master at runtime.
INDEX_REGISTRY: Dict[str, Underlying] = {
    "NIFTY": Underlying("NIFTY", "Nifty 50", 13, Segment.IDX_I, 50, 75),
    "BANKNIFTY": Underlying("BANKNIFTY", "Nifty Bank", 25, Segment.IDX_I, 100, 35),
    "FINNIFTY": Underlying("FINNIFTY", "Nifty Fin Services", 27, Segment.IDX_I, 50, 65),
    "MIDCPNIFTY": Underlying("MIDCPNIFTY", "Nifty Midcap Select", 442, Segment.IDX_I, 25, 140),
    "NIFTYNXT50": Underlying("NIFTYNXT50", "Nifty Next 50", 38, Segment.IDX_I, 100, 25),
    "SENSEX": Underlying("SENSEX", "BSE Sensex", 51, Segment.IDX_I, 100, 20),
    "BANKEX": Underlying("BANKEX", "BSE Bankex", 69, Segment.IDX_I, 100, 30),
}


def get_underlying(key: str) -> Underlying:
    """Look up a registered underlying by (case-insensitive) key."""
    k = key.strip().upper()
    if k not in INDEX_REGISTRY:
        valid = ", ".join(sorted(INDEX_REGISTRY))
        raise KeyError(f"Unknown underlying '{key}'. Known keys: {valid}")
    return INDEX_REGISTRY[k]


@dataclass
class Settings:
    """Runtime settings, populated from environment / .env when available."""

    client_id: Optional[str] = None
    access_token: Optional[str] = None
    api_base: str = "https://api.dhan.co/v2"
    min_request_interval: float = 3.1   # seconds; API allows 1 unique req / 3s
    timeout: float = 15.0
    max_retries: int = 3
    cache_dir: str = ".cache"

    @classmethod
    def from_env(cls, load_dotenv_file: bool = True) -> "Settings":
        if load_dotenv_file:
            try:
                from dotenv import load_dotenv

                load_dotenv()
            except Exception:
                pass
        return cls(
            client_id=os.getenv("DHAN_CLIENT_ID"),
            access_token=os.getenv("DHAN_ACCESS_TOKEN"),
            api_base=os.getenv("DHAN_API_BASE", "https://api.dhan.co/v2"),
            min_request_interval=float(os.getenv("DHAN_MIN_REQUEST_INTERVAL", "3.1")),
        )

    @property
    def has_credentials(self) -> bool:
        return bool(self.client_id and self.access_token
                    and self.access_token != "your_jwt_access_token_here")
