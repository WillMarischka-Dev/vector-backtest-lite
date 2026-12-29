"""Public Binance daily candles + synthetic OHLCV fallback."""

from __future__ import annotations

import numpy as np
import pandas as pd
import requests

BINANCE_KLINES_URL = "https://data-api.binance.vision/api/v3/klines"


def fetch_binance_daily(symbol: str = "SOLUSDT", days: int = 730, timeout: int = 15) -> pd.DataFrame:
    resp = requests.get(
        BINANCE_KLINES_URL,
        params={"symbol": symbol.upper(), "interval": "1d", "limit": min(days, 1000)},
        timeout=timeout,
    )
    resp.raise_for_status()
    rows = resp.json()
    recs = [
        {
            "timestamp": pd.to_datetime(int(r[0]), unit="ms", utc=True),
            "open": float(r[1]),
            "high": float(r[2]),
            "low": float(r[3]),
            "close": float(r[4]),
            "volume": float(r[5]),
        }
        for r in rows
    ]
    return pd.DataFrame(recs).set_index("timestamp")


def generate_synthetic_ohlcv(days: int = 720, seed: int = 61, edge: float = 0.12) -> pd.DataFrame:
    """Generate daily synthetic OHLCV with mild serial correlation for backtesting."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=days, freq="1D", tz="UTC")
    rets = rng.normal(0.0004, 0.025, size=days)
    for t in range(1, days):
        rets[t] += edge * rets[t - 1]
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = 100.0
    wick = np.abs(rng.normal(0.01, 0.004, size=days))
    high = np.maximum(open_, close) * (1.0 + wick)
    low = np.minimum(open_, close) * np.maximum(0.05, 1.0 - wick)
    vol = rng.lognormal(12.0, 0.35, size=days)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )
