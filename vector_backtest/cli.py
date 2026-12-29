"""CLI entrypoint for vector-backtest-lite."""

from __future__ import annotations

import argparse
from .data import fetch_binance_daily, generate_synthetic_ohlcv
from .engine import BacktestConfig, ma_cross_signal, run_backtest, walk_forward_backtest


def run_cli(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description="Vectorized crypto backtester with walk-forward.")
    parser.add_argument("--symbol", default="SOLUSDT")
    parser.add_argument("--days", type=int, default=720)
    parser.add_argument("--fee-bps", type=float, default=10.0)
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)

    if args.offline:
        df = generate_synthetic_ohlcv(days=args.days)
        src = "synthetic"
    else:
        try:
            df = fetch_binance_daily(args.symbol, days=args.days)
            src = "binance-public"
        except Exception:
            df = generate_synthetic_ohlcv(days=args.days)
            src = "synthetic-fallback"

    cfg = BacktestConfig(fee_bps=args.fee_bps, slippage_bps=args.slippage_bps)
    res = run_backtest(df["close"], ma_cross_signal(df["close"], 10, 40), cfg)
    m = res.metrics

    grid = [
        {"fast": 5, "slow": 20},
        {"fast": 10, "slow": 40},
        {"fast": 20, "slow": 60},
    ]
    wf = walk_forward_backtest(
        df["close"],
        lambda c, p: ma_cross_signal(c, p["fast"], p["slow"]),
        grid,
        train_bars=240,
        test_bars=120,
        config=cfg,
    )
    om = wf["oos_metrics"]

    lines = [
        f"=== Vector Backtest Lite | {args.symbol} ({src}, {len(df)}d, {args.fee_bps + args.slippage_bps:.0f}bp/side) ===",
        f"Full-Sample EMA(10/40): Equity ${m['final_equity']:,.2f} | Ret {m['total_return_pct']:+.1f}% | "
        f"Sharpe {m['sharpe']:.2f} | Sortino {m['sortino']:.2f} | MaxDD {m['max_drawdown_pct']:.1f}%",
        "",
        f"--- Walk-Forward OOS ({len(wf['folds'])} folds, 240d train / 120d test) ---",
    ]
    for f in wf["folds"]:
        lines.append(
            f"  {f['test_start']}..{f['test_end']} | params {f['selected_params']} | "
            f"train Sharpe {f['train_sharpe']:+.2f} -> OOS Sharpe {f['oos_sharpe']:+.2f} ({f['oos_return_pct']:+.1f}%)"
        )
    lines.append(
        f"Combined OOS: Equity ${om['final_equity']:,.2f} | Ret {om['total_return_pct']:+.1f}% | "
        f"Sharpe {om['sharpe']:.2f} | Sortino {om['sortino']:.2f} | MaxDD {om['max_drawdown_pct']:.1f}%"
    )
    out = "\n".join(lines)
    print(out)
    return out
