"""Minimal vectorized backtester with fees, slippage, walk-forward splits, and honest metrics."""

from .engine import (
    BacktestConfig,
    BacktestResult,
    compute_metrics,
    ma_cross_signal,
    momentum_signal,
    run_backtest,
    walk_forward_backtest,
)
from .data import fetch_binance_daily, generate_synthetic_ohlcv

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "compute_metrics",
    "ma_cross_signal",
    "momentum_signal",
    "run_backtest",
    "walk_forward_backtest",
    "fetch_binance_daily",
    "generate_synthetic_ohlcv",
]
