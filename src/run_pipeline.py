"""End-to-end Stock Price Analysis & Trend pipeline runner."""

from __future__ import annotations

from src.analysis import run_stock_eda
from src.chart_exporter import export_all_visuals
from src.cleaning import audit_and_clean_stock_data
from src.models import train_and_evaluate_models


def main() -> None:
    cleaned_df, cleaning_report = audit_and_clean_stock_data()
    analysis_summary = run_stock_eda(cleaned_df)
    model_bundle = train_and_evaluate_models(cleaned_df)
    exported = export_all_visuals(
        cleaned_df,
        cleaning_report=cleaning_report,
        analysis_summary=analysis_summary,
        eval_summary=model_bundle["evaluation"],
    )

    clf = model_bundle["evaluation"]["classification_task"]
    reg = model_bundle["evaluation"]["regression_task"]
    print(f"Cleaned rows: {cleaning_report['cleaned_row_count']} (removed {cleaning_report['rows_removed']} duplicates)")
    print(f"LogReg Accuracy: {clf['logistic_regression']['accuracy']:.4f}")
    print(f"NaiveBayes Accuracy: {clf['naive_bayes']['accuracy']:.4f}")
    print(f"Ridge Next-Close MAE: ${reg['ridge_regression']['mae_usd']} (R2: {reg['ridge_regression']['r2_score']})")
    print(f"Exported {len(exported['charts'])} charts and {len(exported['screenshots'])} screenshots.")


if __name__ == "__main__":
    main()
