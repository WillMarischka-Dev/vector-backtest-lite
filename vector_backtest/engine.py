"""Vectorized backtesting engine with 1-bar lag, costs, metrics, and walk-forward splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np
import pandas as pd

ANNUAL_DAYS = 365.0


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 10_000.0
    fee_bps: float = 10.0       # per side
    slippage_bps: float = 5.0   # per side
    allow_short: bool = True


@dataclass(frozen=True)
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    positions: pd.Series
    metrics: dict[str, float]


def ma_cross_signal(close: pd.Series, fast: int = 10, slow: int = 40) -> pd.Series:
    """+1 when fast EMA > slow EMA, -1 when below."""
    f = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    s = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    sig = pd.Series(0.0, index=close.index)
    sig = sig.where(s.isna(), np.where(f > s, 1.0, -1.0))
    return sig


def momentum_signal(close: pd.Series, lookback: int = 20) -> pd.Series:
    """Sign of trailing N-day return."""
    ret = close.pct_change(lookback)
    return np.sign(ret).fillna(0.0)


def compute_metrics(returns: pd.Series, positions: pd.Series, initial_capital: float = 10_000.0) -> dict[str, float]:
    """Compute honest performance metrics (365-day crypto annualization)."""
    r = returns.fillna(0.0)
    equity = initial_capital * (1.0 + r).cumprod()
    n = len(r)
    total_ret = float(equity.iloc[-1] / initial_capital - 1.0) if n > 0 else 0.0
    cagr = float((equity.iloc[-1] / initial_capital) ** (ANNUAL_DAYS / max(n, 1)) - 1.0) if equity.iloc[-1] > 0 else -1.0
    vol = float(r.std(ddof=1) * np.sqrt(ANNUAL_DAYS)) if n > 1 else 0.0
    sharpe = float((r.mean() / r.std(ddof=1)) * np.sqrt(ANNUAL_DAYS)) if n > 1 and r.std(ddof=1) > 0 else 0.0

    downside = r[r < 0.0]
    down_std = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(ANNUAL_DAYS)) if len(downside) > 0 else 0.0
    sortino = float((r.mean() * ANNUAL_DAYS) / down_std) if down_std > 0 else 0.0

    peak = equity.cummax()
    dd = (equity / peak) - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    active = r[positions != 0.0]
    win_rate = float((active > 0).mean()) if len(active) > 0 else 0.0
    gains = float(active[active > 0].sum())
    losses = float(abs(active[active < 0].sum()))
    profit_factor = gains / losses if losses > 0 else (float("inf") if gains > 0 else 0.0)
    turnover = float(positions.diff().abs().fillna(positions.abs()).sum())

    return {
        "final_equity": float(equity.iloc[-1]),
        "total_return_pct": total_ret * 100.0,
        "cagr_pct": cagr * 100.0,
        "ann_vol_pct": vol * 100.0,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown_pct": max_dd * 100.0,
        "calmar": calmar,
        "win_rate_pct": win_rate * 100.0,
        "profit_factor": profit_factor,
        "total_turnover": turnover,
    }


def run_backtest(
    close: pd.Series,
    raw_signal: pd.Series,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Run a strictly 1-bar lagged vectorized backtest with fees and slippage."""
    cfg = config or BacktestConfig()
    sig = raw_signal.reindex(close.index).fillna(0.0).clip(-1.0, 1.0)
    if not cfg.allow_short:
        sig = sig.clip(lower=0.0)

    # Strict 1-bar execution lag: signal at t-1 earns return from t-1 to t
    pos = sig.shift(1).fillna(0.0)
    asset_ret = close.pct_change().fillna(0.0)
    turnover = pos.diff().abs().fillna(pos.abs())
    cost_rate = (cfg.fee_bps + cfg.slippage_bps) / 10_000.0
    strat_ret = (pos * asset_ret) - (turnover * cost_rate)
    equity = cfg.initial_capital * (1.0 + strat_ret).cumprod()
    metrics = compute_metrics(strat_ret, pos, cfg.initial_capital)
    return BacktestResult(equity=equity, returns=strat_ret, positions=pos, metrics=metrics)


def walk_forward_backtest(
    close: pd.Series,
    signal_factory: Callable[[pd.Series, dict], pd.Series],
    param_grid: list[dict],
    train_bars: int = 240,
    test_bars: int = 90,
    config: BacktestConfig | None = None,
) -> dict[str, object]:
    """Rolling walk-forward evaluation: pick best params on train, measure strictly OOS on test."""
    cfg = config or BacktestConfig()
    oos_returns = []
    oos_positions = []
    folds = []

    start = 0
    while start + train_bars + test_bars <= len(close):
        train_slice = close.iloc[start : start + train_bars]
        test_slice = close.iloc[start + train_bars : start + train_bars + test_bars]

        best_params = param_grid[0]
        best_sharpe = -1e9
        for params in param_grid:
            res = run_backtest(train_slice, signal_factory(train_slice, params), cfg)
            if res.metrics["sharpe"] > best_sharpe:
                best_sharpe = res.metrics["sharpe"]
                best_params = params

        # Compute signal on train+test to avoid warmup NaNs at test boundary, evaluate ONLY on test
        combined = close.iloc[start : start + train_bars + test_bars]
        full_sig = signal_factory(combined, best_params)
        test_sig = full_sig.loc[test_slice.index]
        test_res = run_backtest(test_slice, test_sig, cfg)

        oos_returns.append(test_res.returns)
        oos_positions.append(test_res.positions)
        folds.append(
            {
                "test_start": str(test_slice.index[0].date()),
                "test_end": str(test_slice.index[-1].date()),
                "selected_params": best_params,
                "train_sharpe": best_sharpe,
                "oos_sharpe": test_res.metrics["sharpe"],
                "oos_return_pct": test_res.metrics["total_return_pct"],
            }
        )
        start += test_bars

    if not oos_returns:
        raise ValueError("Series too short for requested train_bars + test_bars")

    cat_ret = pd.concat(oos_returns)
    cat_pos = pd.concat(oos_positions)
    oos_metrics = compute_metrics(cat_ret, cat_pos, cfg.initial_capital)
    return {"folds": folds, "oos_metrics": oos_metrics}
