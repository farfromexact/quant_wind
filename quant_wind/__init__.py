"""Industry ETF rotation research toolkit."""

from .data_provider import MarketData, WindDataError, generate_sample_market_data, read_universe
from .strategy import BacktestConfig, BacktestResult, run_rotation_backtest

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "MarketData",
    "WindDataError",
    "generate_sample_market_data",
    "read_universe",
    "run_rotation_backtest",
]
