# Stock Price Analysis & Trend Prediction

An end-to-end **Data Science & Analytics** project analyzing multi-ticker equity OHLCV data (`AAPL`, `MSFT`, `NVDA`, `AMZN`, `GOOGL`) across **Data Cleaning**, **Technical Indicator Engineering**, **Quantitative EDA**, **Graphs & Charts**, **Chronological Prediction Models**, and an interactive **Streamlit Dashboard**.

## Deliverable Checklist

- **Data Cleaning**: Deduplicated `2` duplicate `(Date, Ticker)` entries -> `2,070` unique records (`2023-06-01` to `2024-12-31`), forward-filled missing OHLC prices, imputed missing `Volume` with ticker medians, enforced OHLC invariants, and engineered `MA_20`, `MA_50`, `MACD`, `RSI_14`, `Volatility_20D`, `Golden_Cross`, and `Normalized_Index` into `data/stock_prices_cleaned.csv` + `outputs/cleaning_report.json`.
- **Analysis**: Per-ticker cumulative return, annualized return & volatility, max drawdown, return/volatility ratio, and 5×5 cross-ticker return correlation matrix saved to `outputs/analysis_summary.json`.
- **Visualization**: 8 high-resolution PNG charts in `outputs/charts/` plus interactive Altair charts inside the Streamlit dashboard.
- **Prediction Models** (Chronological 80/20 out-of-sample split per ticker, zero look-ahead leakage):
  - **Next-Day Trend Direction (`Up` vs. `Down`)**: Logistic Regression (`52.5%` out-of-sample test accuracy, `65.1%` F1) vs. Naive Bayes (`49.4%` accuracy).
  - **Next-Day Closing Price Forecast**: Closed-form Ridge Regression (`MAE: $5.05`, `RMSE: $6.80`, `MAPE: 1.41%`, `R²: 0.999`) compared against Persistence Baseline (`RMSE: $6.92`).
- **Dashboard Creation**: 4-tab Streamlit web app (`app.py`) with date/ticker filters, interactive trend simulator, and downloadable cleaned CSV.
- **Notebook & Output Screenshots**: `notebooks/stock_price_analysis_and_modeling.ipynb` and summary snapshots in `outputs/screenshots/`.

## Output Previews

![Dashboard Overview](outputs/screenshots/dashboard_overview.png)
![Data Cleaning and EDA Summary](outputs/screenshots/eda_analysis_summary.png)
![Prediction Models Evaluation](outputs/screenshots/prediction_models_output.png)

## Project Structure

```text
stock-price-analysis/
├── .streamlit/
│   └── config.toml                          # Market dark theme
├── data/
│   ├── stock_prices.csv                     # Raw OHLCV dataset (2,072 rows)
│   └── stock_prices_cleaned.csv             # Cleaned + technical indicators (2,070 rows)
├── notebooks/
│   └── stock_price_analysis_and_modeling.ipynb
├── outputs/
│   ├── charts/                              # 8 exported PNG visualizations
│   ├── screenshots/                         # Dashboard, EDA, and ML output snapshots
│   ├── analysis_summary.json                # Per-ticker performance & correlations
│   ├── cleaning_report.json                 # Before/after data quality audit
│   └── model_evaluation.json                # Chronological classification & forecast metrics
├── src/
│   ├── data_loader.py                       # Loading, RSI/MACD/MA indicators, filtering, KPIs
│   ├── cleaning.py                          # Deduplication, gap fill & OHLC validation
│   ├── analysis.py                          # Drawdown, volatility, Sharpe & correlation EDA
│   ├── models.py                            # Chronological LogReg, Naive Bayes & Ridge models
│   ├── chart_exporter.py                    # PNG chart & summary screenshot generator
│   └── run_pipeline.py                      # End-to-end CLI runner
├── tests/
│   └── test_stock_analysis.py               # Automated unit tests
├── app.py                                   # Interactive multi-tab Streamlit dashboard
└── requirements.txt
```

## Quick Start

1. Install dependencies (if needed):

   ```bash
   pip install -r requirements.txt
   ```

2. Run the full analytics pipeline (cleaning + EDA + models + charts + screenshots):

   ```bash
   python -m src.run_pipeline
   ```

3. Launch the interactive dashboard:

   ```bash
   streamlit run app.py
   ```

4. Run unit tests:

   ```bash
   python -m unittest discover -s tests -v
   ```
