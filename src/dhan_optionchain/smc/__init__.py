"""SMC / ICT scalping engine for Indian index options.

Smart Money Concepts (SMC) and Inner Circle Trader (ICT) price-action analysis
applied to the *underlying* index candles to derive a directional bias and
high risk-reward entries, then mapped to liquid option strikes for scalping.

Pipeline:  candles -> market structure -> ICT concepts -> signal -> option plan
"""

from .candles import CandleSource, fetch_intraday, generate_mock_candles, to_frame
from .structure import find_swings, market_structure, StructureState
from .concepts import (find_fvgs, find_order_blocks, find_liquidity_pools,
                       detect_sweep, dealing_range, premium_discount)
from .killzones import KillzoneConfig, active_killzone, in_killzone
from .signals import SmcSignal, SignalConfig, generate_signal, scan_signals
from .strategies import (Strategy, StrategyContext, PullbackStrategy,
                         TurtleSoupStrategy, CrtStrategy, STRATEGY_REGISTRY,
                         build_strategies, scan_strategies, generate_latest)
from .engine import ScalpEngine, TradePlan, EngineConfig
from .backtest import backtest, BacktestResult
from .datafeed import fetch_intraday_range, fetch_yahoo, YAHOO_SYMBOLS
from .walkforward import walk_forward, WalkForwardResult
from .papertrade import PaperTrader, PaperTradeLog, PaperStats, PaperPosition
from .costs import CostModel, CONSERVATIVE

__all__ = [
    "CandleSource", "fetch_intraday", "generate_mock_candles", "to_frame",
    "find_swings", "market_structure", "StructureState",
    "find_fvgs", "find_order_blocks", "find_liquidity_pools", "detect_sweep",
    "dealing_range", "premium_discount",
    "KillzoneConfig", "active_killzone", "in_killzone",
    "SmcSignal", "SignalConfig", "generate_signal", "scan_signals",
    "Strategy", "StrategyContext", "PullbackStrategy", "TurtleSoupStrategy",
    "CrtStrategy", "STRATEGY_REGISTRY", "build_strategies", "scan_strategies",
    "generate_latest",
    "ScalpEngine", "TradePlan", "EngineConfig",
    "backtest", "BacktestResult",
    "fetch_intraday_range", "fetch_yahoo", "YAHOO_SYMBOLS",
    "walk_forward", "WalkForwardResult",
    "PaperTrader", "PaperTradeLog", "PaperStats", "PaperPosition",
    "CostModel", "CONSERVATIVE",
]
