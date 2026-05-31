"""Tradable option-premium data engine for Indian indices via the Dhan v2 API."""

from .config import INDEX_REGISTRY, Underlying, Settings, Segment
from .client import DhanClient, DhanAPIError
from .chain import build_chain
from .tradability import score_tradability, TradabilityConfig
from .analytics import compute_analytics
from .pipeline import generate_option_premium

__all__ = [
    "INDEX_REGISTRY",
    "Underlying",
    "Settings",
    "Segment",
    "DhanClient",
    "DhanAPIError",
    "build_chain",
    "score_tradability",
    "TradabilityConfig",
    "compute_analytics",
    "generate_option_premium",
]

__version__ = "0.1.0"
