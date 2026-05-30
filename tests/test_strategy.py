import unittest

import pandas as pd

from quant_wind.data_provider import generate_sample_market_data
from quant_wind.strategy import BacktestConfig, run_rotation_backtest


class StrategyTest(unittest.TestCase):
    def setUp(self):
        self.universe = pd.DataFrame(
            {
                "code": [f"ETF{i}.SH" for i in range(8)],
                "name": [f"ETF {i}" for i in range(8)],
            }
        )
        self.market = generate_sample_market_data(self.universe, "2021-01-01", "2023-12-31", seed=7)

    def test_backtest_produces_outputs(self):
        config = BacktestConfig(start_date="2022-01-01", end_date="2023-12-31")
        result = run_rotation_backtest(self.market.prices, self.market.amounts, self.market.names, config)

        self.assertFalse(result.daily.empty)
        self.assertIn("nav", result.daily.columns)
        self.assertGreater(result.daily["nav"].iloc[-1], 0)
        self.assertFalse(result.metrics.empty)
        self.assertIn("annual_return", result.metrics.index)
        self.assertTrue((result.weights.sum(axis=1) <= 1.0000001).all())

    def test_no_eligible_assets_stays_in_cash(self):
        config = BacktestConfig(
            start_date="2022-01-01",
            end_date="2023-12-31",
            min_avg_amount=10**15,
        )
        result = run_rotation_backtest(self.market.prices, self.market.amounts, self.market.names, config)

        self.assertTrue(result.signals.empty)
        self.assertAlmostEqual(result.daily["nav"].iloc[-1], 1.0, places=8)
        self.assertTrue((result.weights.sum(axis=1) == 0).all())

    def test_signal_effective_date_is_after_signal_date(self):
        config = BacktestConfig(start_date="2022-01-01", end_date="2023-12-31")
        result = run_rotation_backtest(self.market.prices, self.market.amounts, self.market.names, config)
        if result.signals.empty:
            self.skipTest("No signals generated for this synthetic sample.")

        self.assertTrue((result.signals["effective_date"] > result.signals["signal_date"]).all())


if __name__ == "__main__":
    unittest.main()
