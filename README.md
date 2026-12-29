# Vector Backtest Lite

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)

Minimal vectorized backtester with fees, slippage, walk-forward splits, and honest metrics (Sharpe, Sortino, max drawdown).

## Features

- Strictly 1-bar lagged execution (`pos = signal.shift(1)`) to eliminate look-ahead bias by construction.
- Configurable per-side fees and slippage in basis points applied to every unit of turnover.
- Honest 365-day crypto metrics: CAGR, annualized volatility, Sharpe, Sortino, Calmar, max drawdown, win rate, profit factor, and total turnover.
- Rolling walk-forward evaluator that selects parameters on each training window and tests strictly out-of-sample.

## Install

```bash
git clone https://github.com/WillMarischka-Dev/vector-backtest-lite.git
cd vector-backtest-lite
pip install -r requirements.txt
```

## Quickstart

Run with live public market data (no API keys required):

```bash
python3 -m vector_backtest --symbol SOLUSDT --days 720 --fee-bps 10 --slippage-bps 5
```

Run offline with deterministic synthetic data:

```bash
python3 -m vector_backtest --symbol SOLUSDT --days 720 --offline
```

Run the test suite:

```bash
python3 -m unittest discover -s tests -v
```

## Example Output

```text
=== Vector Backtest Lite | SOLUSDT (synthetic, 720d, 15bp/side) ===
Full-Sample EMA(10/40): Equity $14,255.30 | Ret +42.6% | Sharpe 0.62 | Sortino 0.60 | MaxDD -62.8%

--- Walk-Forward OOS (4 folds, 240d train / 120d test) ---
  2024-08-28..2024-12-25 | params {'fast': 20, 'slow': 60} | train Sharpe +1.93 -> OOS Sharpe -2.95 (-41.5%)
  2024-12-26..2025-04-24 | params {'fast': 5, 'slow': 20} | train Sharpe -0.88 -> OOS Sharpe +2.62 (+44.0%)
  2025-04-25..2025-08-22 | params {'fast': 20, 'slow': 60} | train Sharpe +0.46 -> OOS Sharpe +1.26 (+17.2%)
  2025-08-23..2025-12-20 | params {'fast': 5, 'slow': 20} | train Sharpe +2.77 -> OOS Sharpe +3.01 (+50.4%)
Combined OOS: Equity $14,839.84 | Ret +48.4% | Sharpe 0.87 | Sortino 0.88 | MaxDD -44.9%
```

## Project Structure

```text
vector-backtest-lite/
├── vector_backtest/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py          # Full-sample + walk-forward OOS report
│   ├── data.py         # Public Binance daily klines + synthetic generator
│   └── engine.py       # Vectorized engine, signals, metrics & walk-forward
├── tests/
│   └── test_backtest.py
├── requirements.txt
└── LICENSE
```

## How It Works

Signals are clipped to `[-1, 1]` (or `[0, 1]` when long-only) and shifted by one bar before multiplying by close-to-close returns. Turnover costs (`fee_bps + slippage_bps`) are deducted on every position change. Walk-forward splits evaluate parameter selection out-of-sample to expose overfitting.

## Disclaimer

Educational/research software. Not financial advice.
