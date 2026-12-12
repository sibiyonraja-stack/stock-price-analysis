"""Generate PNG charts and output summary screenshots for Stock Price Analysis & Trend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
SCREENSHOTS_DIR = PROJECT_ROOT / "outputs" / "screenshots"

BG_COLOR = "#0B0F17"
CARD_COLOR = "#151B26"
GRID_COLOR = "#263042"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"
BULL_GREEN = "#10B981"
BEAR_RED = "#EF4444"
GOLD_ACCENT = "#F59E0B"
BLUE_ACCENT = "#38BDF8"
PURPLE_ACCENT = "#A855F7"

TICKER_COLORS = {
    "AAPL": "#38BDF8",
    "MSFT": "#A855F7",
    "NVDA": "#10B981",
    "AMZN": "#F59E0B",
    "GOOGL": "#EC4899",
}


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf"] if bold else ["segoeui.ttf", "arial.ttf", "calibri.ttf"]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _new_canvas(width: int = 1200, height: int = 680) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (width, height), BG_COLOR)
    return img, ImageDraw.Draw(img)


def _draw_header(draw: ImageDraw.ImageDraw, title: str, subtitle: str, width: int = 1200) -> None:
    draw.rectangle([0, 0, width, 6], fill=BULL_GREEN)
    draw.text((48, 28), title, fill=TEXT_PRIMARY, font=_load_font(30, bold=True))
    draw.text((48, 68), subtitle, fill=TEXT_MUTED, font=_load_font(17))


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: Any) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0])


def _truncate(text: str, max_len: int = 26) -> str:
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def export_normalized_price_trends(df: pd.DataFrame, out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, "Normalized Price Performance (Base = 100)", "Indexed cumulative growth comparison across all 5 tickers")

    x0, y0, x1, y1 = 90, 145, 1080, 580
    axis_font = _load_font(14)
    min_idx = float(df["Normalized_Index"].min()) * 0.95
    max_idx = float(df["Normalized_Index"].max()) * 1.05
    if max_idx <= min_idx:
        max_idx = min_idx + 10.0

    for step in range(5):
        gy = int(y1 - (y1 - y0) * step / 4)
        gval = min_idx + (max_idx - min_idx) * step / 4
        draw.line([(x0, gy), (x1, gy)], fill=GRID_COLOR, width=1)
        lbl = f"{gval:.0f}"
        draw.text((x0 - _text_width(draw, lbl, axis_font) - 10, gy - 8), lbl, fill=TEXT_MUTED, font=axis_font)

    unique_dates = sorted(df["Date"].unique())
    date_to_x = {dt: int(x0 + (i / max(1, len(unique_dates) - 1)) * (x1 - x0)) for i, dt in enumerate(unique_dates)}

    # X-axis date ticks
    for idx_pos in np.linspace(0, max(0, len(unique_dates) - 1), 6, dtype=int):
        dt = unique_dates[idx_pos]
        dt_str = pd.Timestamp(dt).strftime("%Y-%m")
        dx = date_to_x[dt]
        draw.text((dx - _text_width(draw, dt_str, axis_font) // 2, y1 + 14), dt_str, fill=TEXT_MUTED, font=axis_font)

    leg_font = _load_font(16, bold=True)
    for t_idx, (ticker, grp) in enumerate(df.groupby("Ticker")):
        g = grp.sort_values("Date")
        color = TICKER_COLORS.get(str(ticker), BLUE_ACCENT)
        pts = [
            (
                date_to_x[dt],
                int(y1 - ((float(val) - min_idx) / (max_idx - min_idx)) * (y1 - y0)),
            )
            for dt, val in zip(g["Date"], g["Normalized_Index"])
        ]
        if len(pts) > 1:
            draw.line(pts, fill=color, width=3)
            last_x, last_y = pts[-1]
            draw.text((last_x + 8, last_y - 8), f"{ticker} ({g['Normalized_Index'].iloc[-1]:.0f})", fill=color, font=_load_font(14, bold=True))

        lx = 90 + t_idx * 170
        draw.rectangle([lx, 108, lx + 18, 124], fill=color)
        draw.text((lx + 26, 106), str(ticker), fill=TEXT_PRIMARY, font=leg_font)

    img.save(out_path)


def export_ma_crossover_chart(df: pd.DataFrame, ticker: str, out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, f"{ticker} Closing Price & Moving Average Trend", "Daily Close vs. 20-Day SMA and 50-Day SMA crossover signals")

    sub = df[df["Ticker"] == ticker].sort_values("Date").copy()
    if sub.empty:
        img.save(out_path)
        return

    x0, y0, x1, y1 = 90, 145, 1130, 580
    axis_font = _load_font(14)
    low_v = float(min(sub["Close"].min(), sub["MA_20"].min(), sub["MA_50"].min())) * 0.95
    high_v = float(max(sub["Close"].max(), sub["MA_20"].max(), sub["MA_50"].max())) * 1.05

    for step in range(5):
        gy = int(y1 - (y1 - y0) * step / 4)
        gval = low_v + (high_v - low_v) * step / 4
        draw.line([(x0, gy), (x1, gy)], fill=GRID_COLOR, width=1)
        lbl = f"${gval:.0f}"
        draw.text((x0 - _text_width(draw, lbl, axis_font) - 10, gy - 8), lbl, fill=TEXT_MUTED, font=axis_font)

    n = max(1, len(sub) - 1)
    for idx_pos in np.linspace(0, n, 6, dtype=int):
        dt_str = sub["Date"].iloc[idx_pos].strftime("%Y-%m")
        dx = int(x0 + (idx_pos / n) * (x1 - x0))
        draw.text((dx - _text_width(draw, dt_str, axis_font) // 2, y1 + 14), dt_str, fill=TEXT_MUTED, font=axis_font)

    def _pts(col: str) -> list[tuple[int, int]]:
        return [
            (
                int(x0 + (i / n) * (x1 - x0)),
                int(y1 - ((float(val) - low_v) / max(1e-6, high_v - low_v)) * (y1 - y0)),
            )
            for i, val in enumerate(sub[col])
        ]

    draw.line(_pts("Close"), fill="#94A3B8", width=2)
    draw.line(_pts("MA_20"), fill=BULL_GREEN, width=3)
    draw.line(_pts("MA_50"), fill=GOLD_ACCENT, width=3)

    leg_font = _load_font(16, bold=True)
    for ix, (name, col) in enumerate([("Close", "#94A3B8"), ("MA 20", BULL_GREEN), ("MA 50", GOLD_ACCENT)]):
        lx = 90 + ix * 160
        draw.rectangle([lx, 108, lx + 20, 124], fill=col)
        draw.text((lx + 28, 106), name, fill=TEXT_PRIMARY, font=leg_font)

    img.save(out_path)


def export_risk_return_scatter(analysis_summary: dict[str, Any], out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, "Risk vs. Return Profile by Ticker", "Annualized Volatility (%) vs. Total Cumulative Return (%)")

    perf = analysis_summary["ticker_performance"]
    if not perf:
        img.save(out_path)
        return

    vols = [p["annualized_volatility_pct"] for p in perf]
    rets = [p["total_return_pct"] for p in perf]
    min_v, max_v = max(0.0, min(vols) - 5), max(vols) + 6
    min_r, max_r = min(0.0, min(rets) - 10), max(rets) + 20

    x0, y0, x1, y1 = 100, 140, 1120, 575
    axis_font = _load_font(14)
    lbl_font = _load_font(16, bold=True)

    for step in range(5):
        gx = int(x0 + (x1 - x0) * step / 4)
        v_tick = min_v + (max_v - min_v) * step / 4
        draw.line([(gx, y0), (gx, y1)], fill=GRID_COLOR, width=1)
        lbl = f"{v_tick:.0f}%"
        draw.text((gx - _text_width(draw, lbl, axis_font) // 2, y1 + 12), lbl, fill=TEXT_MUTED, font=axis_font)

        gy = int(y1 - (y1 - y0) * step / 4)
        r_tick = min_r + (max_r - min_r) * step / 4
        draw.line([(x0, gy), (x1, gy)], fill=GRID_COLOR, width=1)
        rlbl = f"{r_tick:.0f}%"
        draw.text((x0 - _text_width(draw, rlbl, axis_font) - 10, gy - 8), rlbl, fill=TEXT_MUTED, font=axis_font)

    for p in perf:
        px = int(x0 + ((p["annualized_volatility_pct"] - min_v) / max(1e-6, max_v - min_v)) * (x1 - x0))
        py = int(y1 - ((p["total_return_pct"] - min_r) / max(1e-6, max_r - min_r)) * (y1 - y0))
        col = TICKER_COLORS.get(p["ticker"], BLUE_ACCENT)
        draw.ellipse([px - 14, py - 14, px + 14, py + 14], fill=col, outline=TEXT_PRIMARY, width=2)
        draw.text((px + 18, py - 10), f"{p['ticker']} (+{p['total_return_pct']}%)", fill=TEXT_PRIMARY, font=lbl_font)

    draw.text((520, y1 + 42), "Annualized Volatility (%)", fill=TEXT_MUTED, font=_load_font(16))
    img.save(out_path)


def export_daily_returns_histogram(df: pd.DataFrame, out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, "Daily Return (%) Distribution", "All-ticker daily return frequency with 5% Value-at-Risk (VaR) threshold")

    rets = df["Daily_Return_Pct"].dropna().astype(float).to_numpy()
    counts, bin_edges = np.histogram(rets, bins=16, range=(-6.0, 6.0))
    max_cnt = max(1, int(counts.max()))
    var_5 = float(np.percentile(rets, 5))

    x0, y0, x1, y1 = 90, 145, 1130, 565
    axis_font = _load_font(13)
    val_font = _load_font(13, bold=True)

    for step in range(5):
        gy = int(y1 - (y1 - y0) * step / 4)
        gval = int(round(max_cnt * step / 4))
        draw.line([(x0, gy), (x1, gy)], fill=GRID_COLOR, width=1)
        lbl = str(gval)
        draw.text((x0 - _text_width(draw, lbl, axis_font) - 10, gy - 8), lbl, fill=TEXT_MUTED, font=axis_font)

    slot_w = (x1 - x0) / len(counts)
    for i, cnt in enumerate(counts):
        bx0 = int(x0 + i * slot_w + 3)
        bx1 = int(x0 + (i + 1) * slot_w - 3)
        bh = int((cnt / max_cnt) * (y1 - y0))
        mid = (bin_edges[i] + bin_edges[i + 1]) / 2.0
        col = BULL_GREEN if mid >= 0 else BEAR_RED
        if bh > 0:
            draw.rectangle([bx0, y1 - bh, bx1, y1], fill=col)
            lbl = str(int(cnt))
            draw.text(((bx0 + bx1 - _text_width(draw, lbl, val_font)) // 2, y1 - bh - 18), lbl, fill=TEXT_PRIMARY, font=val_font)

        if i % 2 == 0:
            blbl = f"{bin_edges[i]:+.1f}%"
            draw.text((bx0, y1 + 12), blbl, fill=TEXT_MUTED, font=axis_font)

    vx = int(x0 + ((var_5 + 6.0) / 12.0) * (x1 - x0))
    for dy in range(y0, y1, 14):
        draw.line([(vx, dy), (vx, min(dy + 8, y1))], fill=GOLD_ACCENT, width=3)
    draw.text((vx - 140, y0 + 10), f"5% VaR: {var_5:.2f}%", fill=GOLD_ACCENT, font=_load_font(16, bold=True))

    img.save(out_path)


def export_rsi_momentum_chart(df: pd.DataFrame, ticker: str, out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, f"{ticker} 14-Day RSI Momentum Oscillator", "Overbought (70) and Oversold (30) technical regime bands")

    sub = df[df["Ticker"] == ticker].sort_values("Date").tail(180)
    x0, y0, x1, y1 = 90, 145, 1130, 580
    axis_font = _load_font(14)

    for rsi_tick, col in [(0, GRID_COLOR), (30, BULL_GREEN), (50, GRID_COLOR), (70, BEAR_RED), (100, GRID_COLOR)]:
        gy = int(y1 - (rsi_tick / 100.0) * (y1 - y0))
        draw.line([(x0, gy), (x1, gy)], fill=col, width=2 if rsi_tick in (30, 70) else 1)
        lbl = str(rsi_tick)
        draw.text((x0 - _text_width(draw, lbl, axis_font) - 10, gy - 8), lbl, fill=TEXT_MUTED, font=axis_font)

    n = max(1, len(sub) - 1)
    pts = [
        (int(x0 + (i / n) * (x1 - x0)), int(y1 - (float(val) / 100.0) * (y1 - y0)))
        for i, val in enumerate(sub["RSI_14"])
    ]
    if len(pts) > 1:
        draw.line(pts, fill=BLUE_ACCENT, width=3)

    draw.text((x0 + 12, int(y1 - 0.70 * (y1 - y0)) - 22), "Overbought (70)", fill=BEAR_RED, font=_load_font(14, bold=True))
    draw.text((x0 + 12, int(y1 - 0.30 * (y1 - y0)) + 6), "Oversold (30)", fill=BULL_GREEN, font=_load_font(14, bold=True))
    img.save(out_path)


def export_correlation_heatmap(analysis_summary: dict[str, Any], out_path: Path) -> None:
    img, draw = _new_canvas(1000, 680)
    _draw_header(draw, "Cross-Ticker Daily Return Correlation Matrix", "Pairwise Pearson correlation across all 5 tracked equities", 1000)

    corr = analysis_summary["return_correlation_matrix"]
    tickers = list(corr.keys())
    n = len(tickers)
    if n == 0:
        img.save(out_path)
        return

    grid_x0, grid_y0 = 210, 155
    cell_sz = min(92, 460 // n)
    hdr_font = _load_font(18, bold=True)
    val_font = _load_font(18, bold=True)

    for i, t_row in enumerate(tickers):
        draw.text((grid_x0 - 80, grid_y0 + i * cell_sz + cell_sz // 2 - 10), t_row, fill=TEXT_PRIMARY, font=hdr_font)
        draw.text((grid_x0 + i * cell_sz + 18, grid_y0 - 32), t_row, fill=TEXT_PRIMARY, font=hdr_font)
        for j, t_col in enumerate(tickers):
            val = float(corr[t_row][t_col])
            intensity = int(np.clip((val - 0.2) / 0.8, 0.0, 1.0) * 165)
            fill_col = (20, 60 + intensity, 95 + intensity // 2)
            cx0 = grid_x0 + j * cell_sz
            cy0 = grid_y0 + i * cell_sz
            draw.rectangle([cx0 + 2, cy0 + 2, cx0 + cell_sz - 2, cy0 + cell_sz - 2], fill=fill_col, outline=BG_COLOR, width=2)
            v_str = f"{val:.2f}"
            draw.text((cx0 + (cell_sz - _text_width(draw, v_str, val_font)) // 2, cy0 + cell_sz // 2 - 10), v_str, fill=TEXT_PRIMARY, font=val_font)

    img.save(out_path)


def export_confusion_matrix_chart(eval_summary: dict[str, Any], out_path: Path) -> None:
    img, draw = _new_canvas(1000, 620)
    clf = eval_summary["classification_task"]
    lr = clf["logistic_regression"]
    cm = lr["confusion_matrix"]
    _draw_header(
        draw,
        "Next-Day Trend Classifier — Confusion Matrix",
        f"Chronological Out-of-Sample Test (n={clf['test_samples']}, Accuracy={lr['accuracy']*100:.1f}%)",
        1000,
    )

    cells = [
        ("True Down (TN)", cm["tn"], BULL_GREEN, 260, 210),
        ("False Up (FP)", cm["fp"], BEAR_RED, 490, 210),
        ("False Down (FN)", cm["fn"], BEAR_RED, 260, 390),
        ("True Up (TP)", cm["tp"], BULL_GREEN, 490, 390),
    ]
    num_font = _load_font(42, bold=True)
    sub_font = _load_font(15, bold=True)
    hdr_font = _load_font(17, bold=True)

    draw.text((295, 165), "Predicted: Down", fill=TEXT_MUTED, font=hdr_font)
    draw.text((535, 165), "Predicted: Up", fill=TEXT_MUTED, font=hdr_font)
    draw.text((85, 285), "Actual: Down", fill=TEXT_MUTED, font=hdr_font)
    draw.text((100, 465), "Actual: Up", fill=TEXT_MUTED, font=hdr_font)

    for label, value, color, cx0, cy0 in cells:
        draw.rounded_rectangle([cx0, cy0, cx0 + 210, cy0 + 155], radius=12, fill=CARD_COLOR, outline=color, width=3)
        val_str = str(value)
        draw.text((cx0 + (210 - _text_width(draw, val_str, num_font)) // 2, cy0 + 38), val_str, fill=color, font=num_font)
        draw.text((cx0 + (210 - _text_width(draw, label, sub_font)) // 2, cy0 + 106), label, fill=TEXT_PRIMARY, font=sub_font)

    draw.rounded_rectangle([740, 210, 945, 545], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw.text((765, 235), "Test Metrics", fill=TEXT_PRIMARY, font=_load_font(20, bold=True))
    for i, (m_name, m_val) in enumerate(
        [
            ("Accuracy", f"{lr['accuracy']*100:.1f}%"),
            ("Precision", f"{lr['precision']*100:.1f}%"),
            ("Recall", f"{lr['recall']*100:.1f}%"),
            ("F1 Score", f"{lr['f1_score']*100:.1f}%"),
        ]
    ):
        yy = 290 + i * 60
        draw.text((765, yy), m_name, fill=TEXT_MUTED, font=_load_font(16))
        draw.text((765, yy + 22), m_val, fill=TEXT_PRIMARY, font=_load_font(20, bold=True))

    img.save(out_path)


def export_feature_importance_chart(eval_summary: dict[str, Any], out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(
        draw,
        "Top Technical Features (Logistic Regression)",
        "Positive weights increase next-day Up odds; negative weights push toward Down",
    )

    weights = eval_summary["classification_task"]["top_feature_weights"][:10][::-1]
    max_abs = max(0.05, max(abs(w["weight"]) for w in weights))
    mid_x, span, y0, y1 = 690, 370, 140, 610
    lbl_font = _load_font(16)
    val_font = _load_font(15, bold=True)

    draw.line([(mid_x, y0), (mid_x, y1)], fill=TEXT_MUTED, width=2)
    row_h = (y1 - y0) / len(weights)
    bar_h = max(18, int(row_h * 0.58))

    for idx, item in enumerate(weights):
        cy = int(y0 + idx * row_h + (row_h - bar_h) / 2)
        wt = float(item["weight"])
        bw = int((abs(wt) / max_abs) * span)
        color = BULL_GREEN if wt >= 0 else BEAR_RED
        if wt >= 0:
            draw.rounded_rectangle([mid_x, cy, mid_x + max(4, bw), cy + bar_h], radius=4, fill=color)
            draw.text((mid_x + bw + 10, cy + 4), f"+{wt:.3f}", fill=TEXT_PRIMARY, font=val_font)
        else:
            draw.rounded_rectangle([mid_x - max(4, bw), cy, mid_x, cy + bar_h], radius=4, fill=color)
            val_str = f"{wt:.3f}"
            draw.text((mid_x - bw - _text_width(draw, val_str, val_font) - 10, cy + 4), val_str, fill=TEXT_PRIMARY, font=val_font)
        draw.text((48, cy + 4), _truncate(item["feature"], 28), fill=TEXT_PRIMARY, font=lbl_font)

    draw.text((mid_x - 165, 108), "← Bearish Signal", fill=BEAR_RED, font=_load_font(16, bold=True))
    draw.text((mid_x + 15, 108), "Bullish Signal →", fill=BULL_GREEN, font=_load_font(16, bold=True))
    img.save(out_path)


def export_output_screenshots(
    cleaning_report: dict[str, Any],
    analysis_summary: dict[str, Any],
    eval_summary: dict[str, Any],
    screenshots_dir: Path = SCREENSHOTS_DIR,
) -> list[Path]:
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    top_perf = analysis_summary["ticker_performance"][0]
    best_sharpe = max(analysis_summary["ticker_performance"], key=lambda r: r["return_vol_ratio"])

    # 1. Dashboard overview
    dash_path = screenshots_dir / "dashboard_overview.png"
    img, draw = _new_canvas(1400, 860)
    _draw_header(draw, "Stock Price Analysis & Trend — Dashboard Overview", "Streamlit + Altair Multi-Ticker Market Analytics", 1400)

    kpis = [
        ("Records Cleaned", f"{cleaning_report['cleaned_row_count']:,}", BLUE_ACCENT),
        ("Top Performer", f"{top_perf['ticker']} (+{top_perf['total_return_pct']}%)", BULL_GREEN),
        ("Best Return/Vol", f"{best_sharpe['ticker']} ({best_sharpe['return_vol_ratio']})", GOLD_ACCENT),
        ("Max Drawdown (Lead)", f"{top_perf['max_drawdown_pct']}%", BEAR_RED),
        ("Test Trend Acc", f"{eval_summary['classification_task']['logistic_regression']['accuracy']*100:.1f}%", PURPLE_ACCENT),
    ]
    for i, (lbl, val, accent) in enumerate(kpis):
        x0 = 48 + i * 265
        draw.rounded_rectangle([x0, 120, x0 + 245, 225], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
        draw.rectangle([x0, 120, x0 + 245, 126], fill=accent)
        draw.text((x0 + 18, 142), lbl, fill=TEXT_MUTED, font=_load_font(16))
        draw.text((x0 + 18, 174), val, fill=TEXT_PRIMARY, font=_load_font(26, bold=True))

    img.paste(Image.open(CHARTS_DIR / "01_normalized_price_trends.png").resize((660, 390)), (48, 255))
    img.paste(Image.open(CHARTS_DIR / "02_nvda_ma_crossover.png").resize((630, 390)), (722, 255))

    draw.rounded_rectangle([48, 668, 1352, 825], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw.text((70, 686), "Key Market & Trend Findings", fill=TEXT_PRIMARY, font=_load_font(20, bold=True))
    for idx, insight in enumerate(analysis_summary["key_insights"][:4]):
        draw.text((70, 722 + idx * 24), f"•  {insight}", fill=TEXT_MUTED, font=_load_font(15))
    img.save(dash_path)
    saved.append(dash_path)

    # 2. Data cleaning & EDA summary
    eda_path = screenshots_dir / "eda_analysis_summary.png"
    img2, draw2 = _new_canvas(1300, 780)
    _draw_header(draw2, "Data Cleaning Audit & Quantitative EDA", "OHLC validation, gap imputation, risk-return profile & correlations", 1300)

    draw2.rounded_rectangle([48, 125, 630, 455], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw2.text((70, 145), "Data Cleaning Audit", fill=TEXT_PRIMARY, font=_load_font(22, bold=True))
    mb = cleaning_report["missing_values_before"]
    clean_lines = [
        f"Raw rows loaded: {cleaning_report['raw_row_count']:,}",
        f"Cleaned rows exported: {cleaning_report['cleaned_row_count']:,}",
        f"Duplicate (Date, Ticker) removed: {cleaning_report['rows_removed']}",
        f"Missing 'Close' forward-filled: {mb.get('Close', 0)} → 0",
        f"Missing 'Volume' median-imputed: {mb.get('Volume', 0)} → 0",
        "Indicators added: MA_20, MA_50, MACD, RSI_14, Volatility_20D",
    ]
    for idx, line in enumerate(clean_lines):
        draw2.text((70, 195 + idx * 36), f"✓  {line}", fill=TEXT_PRIMARY if idx < 3 else BULL_GREEN, font=_load_font(16))

    draw2.rounded_rectangle([660, 125, 1252, 455], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw2.text((682, 145), "Ticker Performance Summary", fill=TEXT_PRIMARY, font=_load_font(22, bold=True))
    for idx, p in enumerate(analysis_summary["ticker_performance"][:5]):
        line = f"{p['ticker']:<6} | Ret: {p['total_return_pct']:+.1f}% | Vol: {p['annualized_volatility_pct']:.1f}% | DD: {p['max_drawdown_pct']:.1f}%"
        draw2.text((682, 195 + idx * 42), line, fill=TEXT_PRIMARY, font=_load_font(17))

    img2.paste(Image.open(CHARTS_DIR / "03_total_return_vs_volatility.png").resize((580, 290)), (48, 475))
    img2.paste(Image.open(CHARTS_DIR / "06_correlation_heatmap.png").resize((590, 290)), (660, 475))
    img2.save(eda_path)
    saved.append(eda_path)

    # 3. Prediction models output screenshot
    ml_path = screenshots_dir / "prediction_models_output.png"
    img3, draw3 = _new_canvas(1300, 780)
    _draw_header(draw3, "Prediction Models — Chronological Evaluation Summary", "Out-of-sample Next-Day Direction Classification & Close Price Forecasting", 1300)

    clf = eval_summary["classification_task"]
    lr = clf["logistic_regression"]
    nb = clf["naive_bayes"]
    reg = eval_summary["regression_task"]
    ridge = reg["ridge_regression"]
    base = reg["persistence_baseline"]

    draw3.rounded_rectangle([48, 125, 635, 390], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw3.text((70, 145), "Classification: Next-Day Trend (Up vs. Down)", fill=TEXT_PRIMARY, font=_load_font(20, bold=True))
    draw3.text((70, 185), f"Chronological Split — Train: {clf['train_samples']}  |  Test: {clf['test_samples']}", fill=TEXT_MUTED, font=_load_font(14))
    draw3.text((70, 225), f"Logistic Regression  →  Acc: {lr['accuracy']*100:.1f}%  |  F1: {lr['f1_score']*100:.1f}%", fill=BULL_GREEN, font=_load_font(18, bold=True))
    draw3.text((70, 262), f"Naive Bayes             →  Acc: {nb['accuracy']*100:.1f}%  |  F1: {nb['f1_score']*100:.1f}%", fill=BLUE_ACCENT, font=_load_font(18, bold=True))
    draw3.text((70, 310), f"Confusion Matrix (LogReg): TN={lr['confusion_matrix']['tn']}, FP={lr['confusion_matrix']['fp']}, FN={lr['confusion_matrix']['fn']}, TP={lr['confusion_matrix']['tp']}", fill=TEXT_PRIMARY, font=_load_font(15))

    draw3.rounded_rectangle([660, 125, 1252, 390], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw3.text((682, 145), "Forecasting: Next-Day Close Price ($)", fill=TEXT_PRIMARY, font=_load_font(20, bold=True))
    draw3.text((682, 185), f"Train: {reg['train_samples']}  |  Test: {reg['test_samples']}", fill=TEXT_MUTED, font=_load_font(14))
    draw3.text((682, 225), f"Ridge Regression      →  MAE: ${ridge['mae_usd']}  |  MAPE: {ridge['mape_pct']}%", fill=GOLD_ACCENT, font=_load_font(18, bold=True))
    draw3.text((682, 262), f"Persistence Baseline  →  MAE: ${base['mae_usd']}  |  MAPE: {base['mape_pct']}%", fill=TEXT_MUTED, font=_load_font(17))
    draw3.text((682, 310), f"Ridge R² Score: {ridge['r2_score']}", fill=TEXT_PRIMARY, font=_load_font(17, bold=True))

    img3.paste(Image.open(CHARTS_DIR / "07_model_confusion_matrix.png").resize((585, 355)), (48, 405))
    img3.paste(Image.open(CHARTS_DIR / "08_feature_importance.png").resize((590, 355)), (660, 405))
    img3.save(ml_path)
    saved.append(ml_path)

    return saved


def export_all_visuals(
    df: pd.DataFrame,
    cleaning_report: dict[str, Any],
    analysis_summary: dict[str, Any],
    eval_summary: dict[str, Any],
    charts_dir: Path = CHARTS_DIR,
    screenshots_dir: Path = SCREENSHOTS_DIR,
) -> dict[str, list[Path]]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    lead_ticker = analysis_summary["ticker_performance"][0]["ticker"] if analysis_summary["ticker_performance"] else "NVDA"

    chart_paths = [
        charts_dir / "01_normalized_price_trends.png",
        charts_dir / "02_nvda_ma_crossover.png",
        charts_dir / "03_total_return_vs_volatility.png",
        charts_dir / "04_daily_returns_distribution.png",
        charts_dir / "05_rsi_momentum_trend.png",
        charts_dir / "06_correlation_heatmap.png",
        charts_dir / "07_model_confusion_matrix.png",
        charts_dir / "08_feature_importance.png",
    ]

    export_normalized_price_trends(df, chart_paths[0])
    export_ma_crossover_chart(df, lead_ticker, chart_paths[1])
    export_risk_return_scatter(analysis_summary, chart_paths[2])
    export_daily_returns_histogram(df, chart_paths[3])
    export_rsi_momentum_chart(df, lead_ticker, chart_paths[4])
    export_correlation_heatmap(analysis_summary, chart_paths[5])
    export_confusion_matrix_chart(eval_summary, chart_paths[6])
    export_feature_importance_chart(eval_summary, chart_paths[7])

    screenshots = export_output_screenshots(
        cleaning_report=cleaning_report,
        analysis_summary=analysis_summary,
        eval_summary=eval_summary,
        screenshots_dir=screenshots_dir,
    )
    return {"charts": chart_paths, "screenshots": screenshots}
