"""Quantitative Exploratory Data Analysis (EDA) for Stock Price & Trend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "analysis_summary.json"


def _max_drawdown_pct(prices: pd.Series) -> float:
    if prices.empty:
        return 0.0
    cum_max = prices.cummax()
    drawdowns = (prices / cum_max - 1.0) * 100.0
    return round(float(drawdowns.min()), 2)


def run_stock_eda(
    df: pd.DataFrame,
    output_path: str | Path | None = ANALYSIS_OUTPUT_PATH,
) -> dict[str, Any]:
    """Compute per-ticker performance metrics, drawdowns, correlations, and insights."""
    ticker_summaries: list[dict[str, Any]] = []

    for ticker, grp in df.groupby("Ticker"):
        g = grp.sort_values("Date")
        close = g["Close"].astype(float)
        rets = g["Daily_Return_Pct"].astype(float)

        start_p = float(close.iloc[0])
        end_p = float(close.iloc[-1])
        total_ret = (end_p / start_p - 1.0) * 100.0 if start_p > 0 else 0.0
        n_days = max(1, len(g) - 1)
        ann_ret = ((end_p / start_p) ** (252.0 / n_days) - 1.0) * 100.0 if start_p > 0 and end_p > 0 else 0.0
        ann_vol = float(rets.std(ddof=1) * np.sqrt(252.0)) if len(rets) > 2 else 0.0
        sharpe_approx = ann_ret / ann_vol if ann_vol > 0 else 0.0
        max_dd = _max_drawdown_pct(close)

        ticker_summaries.append(
            {
                "ticker": str(ticker),
                "sector": str(g["Sector"].iloc[0]),
                "start_price": round(start_p, 2),
                "end_price": round(end_p, 2),
                "total_return_pct": round(total_ret, 2),
                "annualized_return_pct": round(ann_ret, 2),
                "annualized_volatility_pct": round(ann_vol, 2),
                "return_vol_ratio": round(sharpe_approx, 2),
                "max_drawdown_pct": max_dd,
                "best_day_pct": round(float(rets.max()), 2),
                "worst_day_pct": round(float(rets.min()), 2),
                "avg_daily_volume_m": round(float(g["Volume"].mean()) / 1_000_000.0, 2),
                "latest_rsi_14": round(float(g["RSI_14"].iloc[-1]), 1),
                "golden_cross_active": bool(g["Golden_Cross"].iloc[-1]),
            }
        )

    ticker_summaries.sort(key=lambda row: row["total_return_pct"], reverse=True)

    # Cross-ticker daily return correlation matrix
    pivot_ret = df.pivot_table(index="Date", columns="Ticker", values="Daily_Return_Pct").dropna()
    corr_matrix = pivot_ret.corr().round(3)
    corr_dict = {
        str(r): {str(c): float(corr_matrix.loc[r, c]) for c in corr_matrix.columns}
        for r in corr_matrix.index
    }

    top_performer = ticker_summaries[0] if ticker_summaries else {"ticker": "N/A", "total_return_pct": 0.0}
    lowest_vol = min(ticker_summaries, key=lambda r: r["annualized_volatility_pct"]) if ticker_summaries else {"ticker": "N/A", "annualized_volatility_pct": 0.0}
    highest_sharpe = max(ticker_summaries, key=lambda r: r["return_vol_ratio"]) if ticker_summaries else {"ticker": "N/A", "return_vol_ratio": 0.0}

    date_min = df["Date"].min().strftime("%Y-%m-%d") if not df.empty else "N/A"
    date_max = df["Date"].max().strftime("%Y-%m-%d") if not df.empty else "N/A"
    golden_count = sum(1 for row in ticker_summaries if row["golden_cross_active"])

    insights = [
        f"Analyzed {len(df):,} cleaned OHLCV records across {len(ticker_summaries)} tickers from {date_min} to {date_max}.",
        f"Top total return leader is {top_performer['ticker']} (+{top_performer['total_return_pct']}% cumulative return).",
        f"Best risk-adjusted Return/Volatility ratio belongs to {highest_sharpe['ticker']} ({highest_sharpe['return_vol_ratio']}).",
        f"Lowest annualized volatility is {lowest_vol['ticker']} ({lowest_vol['annualized_volatility_pct']}%), offering steadier trend behavior.",
        f"{golden_count} of {len(ticker_summaries)} tickers currently show a bullish Golden Cross (MA_20 > MA_50).",
    ]

    summary: dict[str, Any] = {
        "total_records": int(len(df)),
        "date_range": {"start": date_min, "end": date_max},
        "ticker_performance": ticker_summaries,
        "return_correlation_matrix": corr_dict,
        "key_insights": insights,
    }

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
