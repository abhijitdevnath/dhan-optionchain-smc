"""Typed data models for parsed option-chain rows."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class OptionQuote:
    """A single option (one side: CE or PE) at one strike."""

    option_type: str            # "CE" or "PE"
    last_price: float
    average_price: float
    oi: int
    previous_oi: int
    volume: int
    previous_volume: int
    previous_close_price: float
    implied_volatility: float
    delta: float
    gamma: float
    theta: float
    vega: float
    top_bid_price: float
    top_bid_quantity: int
    top_ask_price: float
    top_ask_quantity: int
    security_id: Optional[int] = None

    @classmethod
    def from_api(cls, option_type: str, raw: dict) -> "OptionQuote":
        greeks = raw.get("greeks") or {}
        return cls(
            option_type=option_type,
            last_price=_f(raw.get("last_price")),
            average_price=_f(raw.get("average_price")),
            oi=_i(raw.get("oi")),
            previous_oi=_i(raw.get("previous_oi")),
            volume=_i(raw.get("volume")),
            previous_volume=_i(raw.get("previous_volume")),
            previous_close_price=_f(raw.get("previous_close_price")),
            implied_volatility=_f(raw.get("implied_volatility")),
            delta=_f(greeks.get("delta")),
            gamma=_f(greeks.get("gamma")),
            theta=_f(greeks.get("theta")),
            vega=_f(greeks.get("vega")),
            top_bid_price=_f(raw.get("top_bid_price")),
            top_bid_quantity=_i(raw.get("top_bid_quantity")),
            top_ask_price=_f(raw.get("top_ask_price")),
            top_ask_quantity=_i(raw.get("top_ask_quantity")),
            security_id=_opt_i(raw.get("security_id")),
        )

    def as_dict(self) -> dict:
        return asdict(self)


def _f(v) -> float:
    try:
        return float(v) if v is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _i(v) -> int:
    try:
        return int(v) if v is not None else 0
    except (TypeError, ValueError):
        return 0


def _opt_i(v) -> Optional[int]:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None
