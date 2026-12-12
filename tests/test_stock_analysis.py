"""Unit tests for Stock Price Analysis cleaning, indicators, EDA, and models."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import run_stock_eda
from src.cleaning import audit_and_clean_stock_data
from src.data_loader import DEFAULT_DATA_PATH, compute_kpis, filter_stock_data
from src.models import predict_next_day_trend, train_and_evaluate_models


class TestStockPriceAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cleaned_df, cls.cleaning_report = audit_and_clean_stock_data(
            DEFAULT_DATA_PATH, output_csv_path=None, report_path=None
        )
        cls.model_bundle = train_and_evaluate_models(cls.cleaned_df, output_path=None)

    def test_cleaning_removes_duplicates_and_enforces_ohlc(self) -> None:
        self.assertGreaterEqual(self.cleaning_report["rows_removed"], 2)
        self.assertEqual(self.cleaning_report["missing_values_after"]["Close"], 0)
        self.assertEqual(self.cleaning_report["missing_values_after"]["Volume"], 0)
        self.assertTrue((self.cleaned_df["High"] >= self.cleaned_df["Close"]).all())
        self.assertTrue((self.cleaned_df["Low"] <= self.cleaned_df["Close"]).all())

    def test_eda_computes_performance_and_correlations(self) -> None:
        summary = run_stock_eda(self.cleaned_df, output_path=None)
        self.assertEqual(len(summary["ticker_performance"]), 5)
        self.assertGreater(len(summary["key_insights"]), 3)
        self.assertIn("AAPL", summary["return_correlation_matrix"])

    def test_chronological_models_and_live_prediction(self) -> None:
        eval_data = self.model_bundle["evaluation"]
        self.assertGreater(eval_data["classification_task"]["test_samples"], 100)
        self.assertGreater(eval_data["classification_task"]["logistic_regression"]["accuracy"], 0.45)

        pred = predict_next_day_trend(
            self.model_bundle,
            current_close=150.0,
            daily_return_pct=1.0,
            return_lag_1=0.5,
            return_lag_2=0.2,
            return_lag_5=2.5,
            ma_ratio_20=2.0,
            ma_spread=2.5,
            rsi_14=58.0,
            macd_hist=0.3,
            volatility_20d=25.0,
            volume_zscore=0.7,
            intraday_range_pct=1.8,
        )
        self.assertIn(pred["predicted_direction"], ("Bullish (Up)", "Bearish (Down)"))
        self.assertGreater(pred["predicted_next_close"], 100.0)

    def test_filter_and_kpis(self) -> None:
        subset = filter_stock_data(self.cleaned_df, tickers=["NVDA", "AAPL"])
        self.assertEqual(subset["Ticker"].nunique(), 2)
        kpis = compute_kpis(subset)
        self.assertEqual(kpis["tickers_count"], 2)

        empty_kpis = compute_kpis(subset.iloc[0:0])
        self.assertEqual(empty_kpis["tickers_count"], 0)
        self.assertEqual(empty_kpis["best_ticker"], "N/A")


if __name__ == "__main__":
    unittest.main()
