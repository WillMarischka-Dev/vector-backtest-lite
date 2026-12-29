import unittest
import pandas as pd
from vector_backtest import (
    BacktestConfig,
    generate_synthetic_ohlcv,
    ma_cross_signal,
    momentum_signal,
    run_backtest,
    walk_forward_backtest,
)
from vector_backtest.cli import run_cli


class TestVectorBacktest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_synthetic_ohlcv(days=600, seed=61)

    def test_one_bar_lag_no_lookahead(self):
        close = pd.Series([100.0, 100.0, 110.0, 110.0])
        # Signal fires on bar 2 (the day price jumped); must NOT capture bar 2's jump
        sig = pd.Series([0.0, 0.0, 1.0, 1.0])
        res = run_backtest(close, sig, BacktestConfig(fee_bps=0.0, slippage_bps=0.0))
        self.assertAlmostEqual(float(res.returns.iloc[2]), 0.0, places=10)

    def test_fees_reduce_equity(self):
        sig = ma_cross_signal(self.df["close"], 10, 40)
        free = run_backtest(self.df["close"], sig, BacktestConfig(fee_bps=0.0, slippage_bps=0.0))
        paid = run_backtest(self.df["close"], sig, BacktestConfig(fee_bps=15.0, slippage_bps=5.0))
        self.assertLess(paid.metrics["final_equity"], free.metrics["final_equity"])

    def test_walk_forward_runs(self):
        grid = [{"lookback": 10}, {"lookback": 25}]
        wf = walk_forward_backtest(
            self.df["close"],
            lambda c, p: momentum_signal(c, p["lookback"]),
            grid,
            train_bars=200,
            test_bars=100,
        )
        self.assertEqual(len(wf["folds"]), 4)
        self.assertIn("sharpe", wf["oos_metrics"])

    def test_cli_offline(self):
        out = run_cli(["--offline", "--days", "600"])
        self.assertIn("Vector Backtest Lite", out)
        self.assertIn("Combined OOS", out)


if __name__ == "__main__":
    unittest.main()
