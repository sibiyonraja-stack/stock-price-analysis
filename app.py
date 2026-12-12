"""Interactive Stock Price Analysis, Technical Trend & Prediction Dashboard."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.analysis import run_stock_eda
from src.cleaning import audit_and_clean_stock_data
from src.data_loader import (
    DEFAULT_DATA_PATH,
    compute_kpis,
    enrich_technical_indicators,
    filter_stock_data,
    load_stock_data,
)
from src.models import predict_next_day_trend, train_and_evaluate_models

BULL_GREEN = "#10B981"
BEAR_RED = "#EF4444"
BLUE_ACCENT = "#38BDF8"
GOLD_ACCENT = "#F59E0B"

st.set_page_config(
    page_title="Stock Price Analysis & Trend",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_dataset(uploaded_file) -> tuple[pd.DataFrame, dict]:
    if uploaded_file is not None:
        raw_df = load_stock_data(uploaded_file)
        enriched = enrich_technical_indicators(raw_df)
        report = {
            "raw_row_count": int(len(raw_df)),
            "cleaned_row_count": int(len(enriched)),
            "rows_removed": 0,
            "missing_values_before": {},
            "missing_values_after": {col: int(enriched[col].isna().sum()) for col in ("Date", "Ticker", "Close", "Volume") if col in enriched.columns},
            "cleaning_steps_applied": ["Enriched uploaded OHLCV data with technical indicators"],
        }
        return enriched, report
    return audit_and_clean_stock_data(DEFAULT_DATA_PATH, output_csv_path=None, report_path=None)


@st.cache_resource
def get_trained_models(df_len: int, _df: pd.DataFrame) -> dict:
    return train_and_evaluate_models(_df, output_path=None)


def render_overview_tab(filtered_df: pd.DataFrame, focus_ticker: str) -> None:
    st.subheader("Normalized Price Performance (Base = 100)")
    norm_chart = (
        alt.Chart(filtered_df)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("Date:T", title="Trading Date"),
            y=alt.Y("Normalized_Index:Q", title="Indexed Price (Base = 100)"),
            color=alt.Color("Ticker:N"),
            tooltip=["Date:T", "Ticker:N", "Close:Q", "Normalized_Index:Q", "Daily_Return_Pct:Q"],
        )
        .properties(height=320)
    )
    st.altair_chart(norm_chart, width="stretch")

    col_left, col_right = st.columns(2)
    ticker_df = filtered_df[filtered_df["Ticker"] == focus_ticker].sort_values("Date")

    with col_left:
        st.subheader(f"{focus_ticker} Price & Moving Averages (20D / 50D)")
        melted = ticker_df.melt(
            id_vars=["Date"],
            value_vars=["Close", "MA_20", "MA_50"],
            var_name="Series",
            value_name="Price",
        )
        ma_chart = (
            alt.Chart(melted)
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X("Date:T", title="Date"),
                y=alt.Y("Price:Q", title="Price ($)", scale=alt.Scale(zero=False)),
                color=alt.Color(
                    "Series:N",
                    scale=alt.Scale(domain=["Close", "MA_20", "MA_50"], range=["#94A3B8", BULL_GREEN, GOLD_ACCENT]),
                ),
                tooltip=["Date:T", "Series:N", "Price:Q"],
            )
            .properties(height=300)
        )
        st.altair_chart(ma_chart, width="stretch")

    with col_right:
        st.subheader(f"{focus_ticker} 14-Day RSI Momentum")
        rsi_chart = (
            alt.Chart(ticker_df)
            .mark_line(color=BLUE_ACCENT, strokeWidth=2)
            .encode(
                x=alt.X("Date:T", title="Date"),
                y=alt.Y("RSI_14:Q", title="RSI (14)", scale=alt.Scale(domain=[0, 100])),
                tooltip=["Date:T", "RSI_14:Q"],
            )
            .properties(height=300)
        )
        st.altair_chart(rsi_chart, width="stretch")

    col3, col4 = st.columns(2)
    with col3:
        st.subheader(f"{focus_ticker} Daily Returns (%)")
        ret_hist = (
            alt.Chart(ticker_df)
            .mark_bar(color=BULL_GREEN)
            .encode(
                x=alt.X("Daily_Return_Pct:Q", bin=alt.Bin(maxbins=24), title="Daily Return (%)"),
                y=alt.Y("count():Q", title="Trading Days"),
                tooltip=[alt.Tooltip("count():Q", title="Days")],
            )
            .properties(height=270)
        )
        st.altair_chart(ret_hist, width="stretch")

    with col4:
        st.subheader("Daily Trading Volume Trend")
        vol_chart = (
            alt.Chart(ticker_df)
            .mark_bar(color=BLUE_ACCENT, opacity=0.75)
            .encode(
                x=alt.X("Date:T", title="Date"),
                y=alt.Y("Volume:Q", title="Shares Traded"),
                tooltip=["Date:T", "Volume:Q"],
            )
            .properties(height=270)
        )
        st.altair_chart(vol_chart, width="stretch")


def render_cleaning_eda_tab(filtered_df: pd.DataFrame, cleaning_report: dict) -> None:
    summary = run_stock_eda(filtered_df, output_path=None)

    st.subheader("Key Market & Trend Insights")
    for insight in summary["key_insights"]:
        st.markdown(f"- {insight}")

    st.divider()
    st.subheader("Per-Ticker Performance, Drawdown & Technical Snapshot")
    st.dataframe(pd.DataFrame(summary["ticker_performance"]), width="stretch", hide_index=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Data Cleaning Audit")
        st.write(
            f"Raw rows: **{cleaning_report['raw_row_count']:,}** | "
            f"Cleaned rows: **{cleaning_report['cleaned_row_count']:,}** | "
            f"Duplicates removed: **{cleaning_report['rows_removed']}**"
        )
        for step in cleaning_report["cleaning_steps_applied"]:
            st.markdown(f"✓ {step}")

        if cleaning_report["missing_values_before"]:
            audit_rows = [
                {
                    "Column": col,
                    "Missing Before": before_cnt,
                    "Missing After": cleaning_report["missing_values_after"].get(col, 0),
                }
                for col, before_cnt in cleaning_report["missing_values_before"].items()
                if before_cnt > 0 or cleaning_report["missing_values_after"].get(col, 0) > 0
            ]
            if audit_rows:
                st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)

    with right:
        st.subheader("Cross-Ticker Return Correlation")
        corr = summary["return_correlation_matrix"]
        corr_rows = [
            {"Ticker A": r, "Ticker B": c, "Correlation": v}
            for r, cols in corr.items()
            for c, v in cols.items()
        ]
        if corr_rows:
            corr_df = pd.DataFrame(corr_rows)
            heat = (
                alt.Chart(corr_df)
                .mark_rect()
                .encode(
                    x=alt.X("Ticker B:N", title=None),
                    y=alt.Y("Ticker A:N", title=None),
                    color=alt.Color("Correlation:Q", scale=alt.Scale(scheme="viridis", domain=[0, 1])),
                    tooltip=["Ticker A:N", "Ticker B:N", "Correlation:Q"],
                )
                .properties(height=280)
            )
            txt = heat.mark_text(fontSize=13, fontWeight="bold").encode(
                text=alt.Text("Correlation:Q", format=".2f"),
                color=alt.value("#FFFFFF"),
            )
            st.altair_chart(heat + txt, width="stretch")


def render_prediction_models_tab(raw_df: pd.DataFrame) -> None:
    if len(raw_df) < 120:
        st.info("Need at least 120 chronological rows to train time-series models.")
        return

    bundle = get_trained_models(len(raw_df), raw_df)
    eval_data = bundle["evaluation"]
    clf = eval_data["classification_task"]
    lr = clf["logistic_regression"]
    nb = clf["naive_bayes"]
    reg = eval_data["regression_task"]

    st.subheader("1. Next-Day Trend Direction (`Up` vs. `Down`)")
    st.caption(
        "Evaluated strictly on a chronological out-of-sample 80/20 split per ticker using lagged returns, MA ratios, RSI, MACD, volatility, and volume z-score."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("LogReg Accuracy", f"{lr['accuracy'] * 100:.1f}%")
    m2.metric("LogReg F1 Score", f"{lr['f1_score'] * 100:.1f}%")
    m3.metric("Naive Bayes Accuracy", f"{nb['accuracy'] * 100:.1f}%")
    m4.metric("Train / Test Rows", f"{clf['train_samples']} / {clf['test_samples']}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Top Technical Features (Logistic Regression Weights)**")
        weights_df = pd.DataFrame(clf["top_feature_weights"][:10])
        weights_df["Signal"] = weights_df["weight"].apply(lambda w: "Bullish (+)" if w >= 0 else "Bearish (-)")
        fi_chart = (
            alt.Chart(weights_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("weight:Q", title="Standardized Weight"),
                y=alt.Y("feature:N", sort="-x", title=None),
                color=alt.Color("Signal:N", scale=alt.Scale(domain=["Bearish (-)", "Bullish (+)"], range=[BEAR_RED, BULL_GREEN])),
                tooltip=["feature:N", "weight:Q", "Signal:N"],
            )
            .properties(height=320)
        )
        st.altair_chart(fi_chart, width="stretch")

    with right:
        st.markdown("**Confusion Matrix (Out-of-Sample Test Set)**")
        cm = lr["confusion_matrix"]
        cm_df = pd.DataFrame(
            [
                {"Actual": "Down", "Predicted": "Down", "Count": cm["tn"]},
                {"Actual": "Down", "Predicted": "Up", "Count": cm["fp"]},
                {"Actual": "Up", "Predicted": "Down", "Count": cm["fn"]},
                {"Actual": "Up", "Predicted": "Up", "Count": cm["tp"]},
            ]
        )
        cm_chart = (
            alt.Chart(cm_df)
            .mark_rect()
            .encode(
                x=alt.X("Predicted:N", title="Predicted Direction"),
                y=alt.Y("Actual:N", title="Actual Direction"),
                color=alt.Color("Count:Q", scale=alt.Scale(scheme="greens")),
                tooltip=["Actual:N", "Predicted:N", "Count:Q"],
            )
            .properties(height=320)
        )
        text = cm_chart.mark_text(baseline="middle", fontSize=22, fontWeight="bold").encode(
            text="Count:Q", color=alt.value("#FFFFFF")
        )
        st.altair_chart(cm_chart + text, width="stretch")

    st.divider()
    st.subheader("2. Next-Day Closing Price Forecast (`Ridge Regression`)")
    r1, r2, r3 = st.columns(3)
    r1.metric("Ridge Test MAE", f"${reg['ridge_regression']['mae_usd']}")
    r2.metric("Persistence Baseline MAE", f"${reg['persistence_baseline']['mae_usd']}")
    r3.metric("Ridge R² Score", f"{reg['ridge_regression']['r2_score']}")
    st.dataframe(pd.DataFrame(reg["sample_predictions"]), width="stretch", hide_index=True)

    st.divider()
    st.subheader("3. Interactive Trend & Price Simulator")
    with st.form("trend_simulator_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            in_close = st.number_input("Current Close ($)", min_value=5.0, max_value=2000.0, value=145.0)
            in_ret = st.slider("Today's Return (%)", min_value=-8.0, max_value=8.0, value=1.2, step=0.1)
            in_rsi = st.slider("RSI (14)", min_value=10.0, max_value=90.0, value=58.0, step=1.0)
        with c2:
            in_ma20 = st.slider("Price vs. MA20 (%)", min_value=-15.0, max_value=15.0, value=2.5, step=0.5)
            in_maspread = st.slider("MA20 vs. MA50 Spread (%)", min_value=-15.0, max_value=15.0, value=3.0, step=0.5)
            in_vol = st.slider("20D Annualized Volatility (%)", min_value=5.0, max_value=80.0, value=26.0, step=1.0)
        with c3:
            in_macd = st.slider("MACD Histogram", min_value=-5.0, max_value=5.0, value=0.4, step=0.1)
            in_volz = st.slider("Volume Z-Score", min_value=-3.0, max_value=4.0, value=0.8, step=0.1)
            in_lag5 = st.slider("5-Day Momentum (%)", min_value=-15.0, max_value=15.0, value=2.8, step=0.5)
        submitted = st.form_submit_button("Predict Next-Day Trend & Close")

    if submitted:
        pred = predict_next_day_trend(
            bundle,
            current_close=float(in_close),
            daily_return_pct=float(in_ret),
            return_lag_1=float(in_ret) * 0.6,
            return_lag_2=float(in_ret) * 0.3,
            return_lag_5=float(in_lag5),
            ma_ratio_20=float(in_ma20),
            ma_spread=float(in_maspread),
            rsi_14=float(in_rsi),
            macd_hist=float(in_macd),
            volatility_20d=float(in_vol),
            volume_zscore=float(in_volz),
            intraday_range_pct=2.0,
        )
        p1, p2, p3 = st.columns(3)
        p1.metric("Predicted Direction", pred["predicted_direction"])
        p2.metric("Up Probability", f"{pred['probability_up'] * 100:.1f}%")
        p3.metric("Forecast Next Close", f"${pred['predicted_next_close']} ({pred['predicted_return_pct']:+.2f}%)")


def render_explorer_tab(filtered_df: pd.DataFrame) -> None:
    st.subheader("Explore Cleaned OHLCV & Technical Data")
    cols = [
        "Date",
        "Ticker",
        "Sector",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Daily_Return_Pct",
        "MA_20",
        "MA_50",
        "RSI_14",
    ]
    display = filtered_df[cols].sort_values(["Date", "Ticker"], ascending=[False, True]).copy()
    display["Date"] = display["Date"].dt.strftime("%Y-%m-%d")
    st.dataframe(display, width="stretch", hide_index=True)

    csv_bytes = display.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Filtered Cleaned CSV",
        data=csv_bytes,
        file_name="stock_prices_filtered_cleaned.csv",
        mime="text/csv",
    )


def main() -> None:
    st.title("📈 Stock Price Analysis & Trend")
    st.caption(
        "End-to-end Data Cleaning, Technical Indicators, Quantitative EDA, and Chronological Trend Prediction Models."
    )

    with st.sidebar:
        st.header("Market & Filters")
        uploaded_file = st.file_uploader("Upload OHLCV CSV (optional)", type=["csv"])
        raw_df, cleaning_report = get_dataset(uploaded_file)

        all_tickers = sorted(raw_df["Ticker"].unique().tolist())
        selected_tickers = st.multiselect("Tickers", options=all_tickers, default=all_tickers)
        focus_ticker = st.selectbox("Focus Ticker (MA & RSI Charts)", options=selected_tickers or all_tickers)

        min_dt = raw_df["Date"].min().to_pydatetime()
        max_dt = raw_df["Date"].max().to_pydatetime()
        date_range = st.slider("Date Window", min_value=min_dt, max_value=max_dt, value=(min_dt, max_dt))

    filtered_df = filter_stock_data(raw_df, tickers=selected_tickers, date_range=date_range)
    kpis = compute_kpis(filtered_df)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Tickers", f"{kpis['tickers_count']}")
    c2.metric("Trading Days", f"{kpis['trading_days']:,}")
    c3.metric("Top Performer", f"{kpis['best_ticker']}")
    c4.metric("Lead Return", f"+{kpis['best_return_pct']}%")
    c5.metric("Avg Volatility", f"{kpis['avg_volatility_pct']}%")

    if filtered_df.empty:
        st.warning("No trading records match your current selection.")
        return

    t1, t2, t3, t4 = st.tabs(
        ["📊 Price & Trend Charts", "🧹 Data Cleaning & EDA", "🤖 Prediction Models", "🔍 OHLCV Explorer"]
    )
    with t1:
        render_overview_tab(filtered_df, focus_ticker)
    with t2:
        render_cleaning_eda_tab(filtered_df, cleaning_report)
    with t3:
        render_prediction_models_tab(raw_df)
    with t4:
        render_explorer_tab(filtered_df)


if __name__ == "__main__":
    main()
