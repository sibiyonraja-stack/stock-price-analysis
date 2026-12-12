"""Data loading, technical indicator computation, filtering, and KPI helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "stock_prices.csv"


def _compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def enrich_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute moving averages, RSI, MACD, volatility, and indexed prices per ticker."""
    enriched_parts: list[pd.DataFrame] = []
    for _, grp in df.groupby("Ticker", sort=False):
        g = grp.sort_values("Date").copy()
        close = g["Close"].astype(float)

        g["Daily_Return_Pct"] = close.pct_change().fillna(0.0) * 100.0
        g["MA_20"] = close.rolling(window=20, min_periods=1).mean().round(2)
        g["MA_50"] = close.rolling(window=50, min_periods=1).mean().round(2)

        ema_12 = close.ewm(span=12, adjust=False).mean()
        ema_26 = close.ewm(span=26, adjust=False).mean()
        g["MACD"] = (ema_12 - ema_26).round(3)
        g["MACD_Signal"] = g["MACD"].ewm(span=9, adjust=False).mean().round(3)
        g["MACD_Hist"] = (g["MACD"] - g["MACD_Signal"]).round(3)

        g["RSI_14"] = _compute_rsi(close, window=14).round(2)
        g["Volatility_20D"] = (
            g["Daily_Return_Pct"].rolling(window=20, min_periods=5).std().fillna(0.0) * np.sqrt(252.0)
        ).round(2)
        g["Intraday_Range_Pct"] = (((g["High"] - g["Low"]) / close.replace(0.0, np.nan)) * 100.0).fillna(0.0).round(2)

        base_price = float(close.iloc[0]) if len(close) > 0 and close.iloc[0] > 0 else 1.0
        g["Normalized_Index"] = ((close / base_price) * 100.0).round(2)
        g["Golden_Cross"] = g["MA_20"] > g["MA_50"]

        # Lagged features & next-day targets (strictly chronological)
        g["Return_Lag_1"] = g["Daily_Return_Pct"].shift(1).fillna(0.0)
        g["Return_Lag_2"] = g["Daily_Return_Pct"].shift(2).fillna(0.0)
        g["Return_Lag_5"] = close.pct_change(periods=5).fillna(0.0) * 100.0
        vol_mean = g["Volume"].rolling(20, min_periods=5).mean()
        vol_std = g["Volume"].rolling(20, min_periods=5).std().replace(0.0, np.nan)
        g["Volume_ZScore"] = ((g["Volume"] - vol_mean) / vol_std).fillna(0.0).round(3)

        g["Next_Close"] = close.shift(-1)
        g["Next_Day_Return_Pct"] = ((g["Next_Close"] - close) / close * 100.0).round(3)
        g["Next_Day_Up"] = (g["Next_Close"] > close).astype("Int64")

        enriched_parts.append(g)

    combined = pd.concat(enriched_parts, ignore_index=True)
    return combined.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def load_stock_data(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load stock OHLCV CSV, parse dates, and sort chronologically."""
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date", "Ticker"]).copy()
    df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
    if "Sector" not in df.columns:
        df["Sector"] = "Market"
    df["Sector"] = df["Sector"].fillna("Market").astype(str).str.strip()

    for col in ("Open", "High", "Low", "Close", "Adj_Close", "Volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def filter_stock_data(
    df: pd.DataFrame,
    tickers: Iterable[str] | None = None,
    date_range: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Filter stock DataFrame by selected tickers and date window."""
    filtered = df.copy()
    if tickers:
        selected = set(tickers)
        filtered = filtered[filtered["Ticker"].isin(selected)]
    if date_range is not None:
        start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        filtered = filtered[(filtered["Date"] >= start_dt) & (filtered["Date"] <= end_dt)]
    return filtered


def compute_kpis(df: pd.DataFrame) -> dict[str, object]:
    """Compute portfolio/selection KPI summary metrics."""
    if df.empty:
        return {
            "tickers_count": 0,
            "trading_days": 0,
            "best_ticker": "N/A",
            "best_return_pct": 0.0,
            "avg_volatility_pct": 0.0,
            "avg_rsi": 0.0,
        }

    returns_by_ticker: dict[str, float] = {}
    vols: list[float] = []
    for ticker, grp in df.groupby("Ticker"):
        g = grp.sort_values("Date")
        if len(g) >= 2 and g["Close"].iloc[0] > 0:
            total_ret = (float(g["Close"].iloc[-1]) / float(g["Close"].iloc[0]) - 1.0) * 100.0
            returns_by_ticker[str(ticker)] = total_ret
        if "Daily_Return_Pct" in g.columns and len(g) > 5:
            vols.append(float(g["Daily_Return_Pct"].std(ddof=1) * np.sqrt(252.0)))

    best_ticker = max(returns_by_ticker, key=returns_by_ticker.get) if returns_by_ticker else "N/A"
    best_return = round(returns_by_ticker[best_ticker], 1) if best_ticker != "N/A" else 0.0
    avg_vol = round(float(np.mean(vols)), 1) if vols else 0.0
    avg_rsi = round(float(df["RSI_14"].mean()), 1) if "RSI_14" in df.columns else 0.0

    return {
        "tickers_count": int(df["Ticker"].nunique()),
        "trading_days": int(df["Date"].nunique()),
        "best_ticker": best_ticker,
        "best_return_pct": best_return,
        "avg_volatility_pct": avg_vol,
        "avg_rsi": avg_rsi,
    }
