"""Data cleaning, gap imputation, OHLC validation, and technical indicator pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import DEFAULT_DATA_PATH, enrich_technical_indicators, load_stock_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "stock_prices_cleaned.csv"
CLEANING_REPORT_PATH = PROJECT_ROOT / "outputs" / "cleaning_report.json"


def audit_and_clean_stock_data(
    raw_csv_path: str | Path = DEFAULT_DATA_PATH,
    output_csv_path: str | Path | None = CLEANED_DATA_PATH,
    report_path: str | Path | None = CLEANING_REPORT_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate, impute gaps, enforce OHLC invariants, and compute technical indicators."""
    raw_df = pd.read_csv(raw_csv_path)
    missing_before = {col: int(raw_df[col].isna().sum()) for col in raw_df.columns}
    dup_before = int(raw_df.duplicated(subset=["Date", "Ticker"]).sum())

    df = load_stock_data(raw_csv_path)
    df = df.drop_duplicates(subset=["Date", "Ticker"], keep="first").reset_index(drop=True)
    rows_removed = int(len(raw_df) - len(df))

    # Per-ticker gap imputation
    cleaned_parts: list[pd.DataFrame] = []
    for _, grp in df.groupby("Ticker", sort=False):
        g = grp.sort_values("Date").copy()
        for price_col in ("Open", "High", "Low", "Close", "Adj_Close"):
            if price_col in g.columns:
                g[price_col] = g[price_col].ffill().bfill()
        if "Volume" in g.columns:
            med_vol = float(g["Volume"].median()) if g["Volume"].notna().any() else 1_000_000.0
            g["Volume"] = g["Volume"].fillna(round(med_vol, 0)).astype("Int64")

        # Enforce OHLC consistency
        g["High"] = np.maximum(g["High"], np.maximum(g["Open"], g["Close"])).round(2)
        g["Low"] = np.minimum(g["Low"], np.minimum(g["Open"], g["Close"])).round(2)
        cleaned_parts.append(g)

    cleaned_df = pd.concat(cleaned_parts, ignore_index=True)
    cleaned_df = enrich_technical_indicators(cleaned_df)

    if output_csv_path is not None:
        out_path = Path(output_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        export_df = cleaned_df.copy()
        export_df["Date"] = export_df["Date"].dt.strftime("%Y-%m-%d")
        export_df.to_csv(out_path, index=False)

    missing_after = {
        col: int(cleaned_df[col].isna().sum())
        for col in ("Date", "Ticker", "Open", "High", "Low", "Close", "Volume", "MA_20", "RSI_14")
        if col in cleaned_df.columns
    }

    report: dict[str, Any] = {
        "raw_row_count": int(len(raw_df)),
        "cleaned_row_count": int(len(cleaned_df)),
        "duplicate_date_ticker_found": dup_before,
        "rows_removed": rows_removed,
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "cleaning_steps_applied": [
            "Removed duplicate (Date, Ticker) trading records and sorted chronologically",
            "Forward-filled/back-filled missing OHLC prices per ticker",
            "Imputed missing Volume values with per-ticker median volume",
            "Enforced OHLC invariants (High >= max(Open, Close) and Low <= min(Open, Close))",
            "Engineered MA_20, MA_50, EMA/MACD, RSI_14, Volatility_20D, Golden_Cross, and Normalized_Index",
        ],
    }

    if report_path is not None:
        rep_path = Path(report_path)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return cleaned_df, report
