"""Chronological ML prediction models for Next-Day Trend Direction & Price Forecasting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_EVAL_PATH = PROJECT_ROOT / "outputs" / "model_evaluation.json"

FEATURE_COLS = [
    "Daily_Return_Pct",
    "Return_Lag_1",
    "Return_Lag_2",
    "Return_Lag_5",
    "MA_Ratio_20",
    "MA_Spread",
    "RSI_14",
    "MACD_Hist",
    "Volatility_20D",
    "Volume_ZScore",
    "Intraday_Range_Pct",
]


@dataclass
class LogisticRegressionModel:
    weights: np.ndarray
    bias: float
    feature_names: list[str]
    mean: np.ndarray
    std: np.ndarray

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = np.clip(((X - self.mean) / self.std) @ self.weights + self.bias, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


@dataclass
class NaiveBayesModel:
    class_priors: np.ndarray
    feature_means: np.ndarray
    feature_vars: np.ndarray
    feature_names: list[str]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        log_probs = []
        for cls_idx in (0, 1):
            mean = self.feature_means[cls_idx]
            var = self.feature_vars[cls_idx]
            prior = np.log(self.class_priors[cls_idx] + 1e-12)
            likelihood = -0.5 * np.sum(np.log(2.0 * np.pi * var) + ((X - mean) ** 2) / var, axis=1)
            log_probs.append(prior + likelihood)
        stacked = np.vstack(log_probs).T
        stacked -= np.max(stacked, axis=1, keepdims=True)
        exp_scores = np.exp(stacked)
        return (exp_scores / np.sum(exp_scores, axis=1, keepdims=True))[:, 1]

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


@dataclass
class RidgeRegressionModel:
    weights: np.ndarray
    bias: float
    feature_names: list[str]
    mean: np.ndarray
    std: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std) @ self.weights + self.bias


def _prepare_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free lagged feature ratios and drop rows missing future targets."""
    work = df.dropna(subset=["Next_Close", "Next_Day_Up"]).copy()
    work["MA_Ratio_20"] = ((work["Close"] - work["MA_20"]) / work["MA_20"].replace(0.0, np.nan)).fillna(0.0) * 100.0
    work["MA_Spread"] = ((work["MA_20"] - work["MA_50"]) / work["MA_50"].replace(0.0, np.nan)).fillna(0.0) * 100.0
    return work.sort_values(["Ticker", "Date"]).reset_index(drop=True)


def _chronological_split(work: pd.DataFrame, test_ratio: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Split each ticker chronologically (first 80% train, last 20% out-of-sample test)."""
    train_indices: list[int] = []
    test_indices: list[int] = []
    for _, grp in work.groupby("Ticker", sort=False):
        idx = grp.index.to_numpy()
        split_at = max(30, int(round(len(idx) * (1.0 - test_ratio))))
        train_indices.extend(idx[:split_at].tolist())
        test_indices.extend(idx[split_at:].tolist())
    return np.array(train_indices, dtype=int), np.array(test_indices, dtype=int)


def _fit_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    lr: float = 0.05,
    epochs: int = 1200,
    l2_reg: float = 1.0,
) -> LogisticRegressionModel:
    mean = X_train.mean(axis=0)
    std = np.where(X_train.std(axis=0) < 1e-6, 1.0, X_train.std(axis=0))
    X_norm = (X_train - mean) / std
    n_samples, n_features = X_norm.shape
    weights = np.zeros(n_features, dtype=float)
    bias = 0.0

    for _ in range(epochs):
        logits = np.clip(X_norm @ weights + bias, -30.0, 30.0)
        preds = 1.0 / (1.0 + np.exp(-logits))
        error = preds - y_train
        weights -= lr * ((X_norm.T @ error) / n_samples + l2_reg * weights / n_samples)
        bias -= lr * float(np.mean(error))

    return LogisticRegressionModel(weights=weights, bias=bias, feature_names=feature_names, mean=mean, std=std)


def _fit_naive_bayes(X_train: np.ndarray, y_train: np.ndarray, feature_names: list[str]) -> NaiveBayesModel:
    priors = np.array([np.mean(y_train == 0), np.mean(y_train == 1)], dtype=float)
    means = np.vstack([X_train[y_train == 0].mean(axis=0), X_train[y_train == 1].mean(axis=0)])
    vars_ = np.vstack([X_train[y_train == 0].var(axis=0), X_train[y_train == 1].var(axis=0)]) + 1e-2
    return NaiveBayesModel(class_priors=priors, feature_means=means, feature_vars=vars_, feature_names=feature_names)


def _fit_ridge_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    alpha: float = 15.0,
) -> RidgeRegressionModel:
    mean = X_train.mean(axis=0)
    std = np.where(X_train.std(axis=0) < 1e-6, 1.0, X_train.std(axis=0))
    X_norm = (X_train - mean) / std
    y_mean = float(y_train.mean())
    weights = np.linalg.solve(X_norm.T @ X_norm + alpha * np.eye(X_norm.shape[1]), X_norm.T @ (y_train - y_mean))
    return RidgeRegressionModel(weights=weights, bias=y_mean, feature_names=feature_names, mean=mean, std=std)


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    total = max(1, len(y_true))
    accuracy = round((tp + tn) / total, 4)
    precision = round(tp / max(1, tp + fp), 4)
    recall = round(tp / max(1, tp + fn), 4)
    f1 = round(2 * precision * recall / max(1e-9, precision + recall), 4) if (precision + recall) else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _price_regression_metrics(y_true_close: np.ndarray, y_pred_close: np.ndarray) -> dict[str, float]:
    residuals = y_true_close - y_pred_close
    mae = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mape = float(np.mean(np.abs(residuals) / np.maximum(1e-6, y_true_close)) * 100.0)
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true_close - np.mean(y_true_close)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    return {
        "mae_usd": round(mae, 2),
        "rmse_usd": round(rmse, 2),
        "mape_pct": round(mape, 2),
        "r2_score": round(r2, 4),
    }


def train_and_evaluate_models(
    df: pd.DataFrame,
    output_path: str | Path | None = MODEL_EVAL_PATH,
) -> dict[str, Any]:
    """Train chronological Next-Day Trend Classifiers and Price Return Ridge Regressor."""
    work = _prepare_model_frame(df)
    train_idx, test_idx = _chronological_split(work, test_ratio=0.2)

    X = work[FEATURE_COLS].to_numpy(dtype=float)
    y_cls = work["Next_Day_Up"].astype(int).to_numpy()
    y_ret = work["Next_Day_Return_Pct"].astype(float).to_numpy()

    X_train, X_test = X[train_idx], X[test_idx]
    y_train_cls, y_test_cls = y_cls[train_idx], y_cls[test_idx]
    y_train_ret = y_ret[train_idx]

    logreg = _fit_logistic_regression(X_train, y_train_cls, FEATURE_COLS)
    nb = _fit_naive_bayes(X_train, y_train_cls, FEATURE_COLS)
    ridge_ret = _fit_ridge_regression(X_train, y_train_ret, FEATURE_COLS, alpha=25.0)

    logreg_metrics = _classification_metrics(y_test_cls, logreg.predict(X_test))
    nb_metrics = _classification_metrics(y_test_cls, nb.predict(X_test))

    # Convert predicted next-day return % into predicted next-day Close price
    today_close_test = work.iloc[test_idx]["Close"].to_numpy(dtype=float)
    actual_next_close = work.iloc[test_idx]["Next_Close"].to_numpy(dtype=float)
    pred_next_ret = np.clip(ridge_ret.predict(X_test), -10.0, 10.0)
    pred_next_close = today_close_test * (1.0 + pred_next_ret / 100.0)

    ridge_metrics = _price_regression_metrics(actual_next_close, pred_next_close)
    persistence_metrics = _price_regression_metrics(actual_next_close, today_close_test)

    feature_importance = sorted(
        [
            {"feature": name, "weight": round(float(w), 4), "abs_weight": round(abs(float(w)), 4)}
            for name, w in zip(FEATURE_COLS, logreg.weights)
        ],
        key=lambda row: row["abs_weight"],
        reverse=True,
    )

    sample_rows = []
    for pos, idx in enumerate(test_idx[-8:]):
        offset = len(test_idx) - 8 + pos
        row = work.iloc[idx]
        sample_rows.append(
            {
                "date": row["Date"].strftime("%Y-%m-%d"),
                "ticker": str(row["Ticker"]),
                "today_close": round(float(row["Close"]), 2),
                "actual_next_close": round(float(actual_next_close[offset]), 2),
                "predicted_next_close": round(float(pred_next_close[offset]), 2),
            }
        )

    evaluation_summary: dict[str, Any] = {
        "classification_task": {
            "target": "Next-Day Trend Direction (1 = Up, 0 = Down)",
            "split_method": "Chronological 80/20 split per ticker (no look-ahead leakage)",
            "train_samples": int(len(train_idx)),
            "test_samples": int(len(test_idx)),
            "features_used": FEATURE_COLS,
            "logistic_regression": logreg_metrics,
            "naive_bayes": nb_metrics,
            "top_feature_weights": feature_importance,
        },
        "regression_task": {
            "target": "Next-Day Closing Price ($)",
            "train_samples": int(len(train_idx)),
            "test_samples": int(len(test_idx)),
            "ridge_regression": ridge_metrics,
            "persistence_baseline": persistence_metrics,
            "sample_predictions": sample_rows,
        },
    }

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(evaluation_summary, indent=2), encoding="utf-8")

    return {
        "evaluation": evaluation_summary,
        "logistic_regression": logreg,
        "naive_bayes": nb,
        "ridge_regression": ridge_ret,
    }


def predict_next_day_trend(
    model_bundle: dict[str, Any],
    current_close: float,
    daily_return_pct: float,
    return_lag_1: float,
    return_lag_2: float,
    return_lag_5: float,
    ma_ratio_20: float,
    ma_spread: float,
    rsi_14: float,
    macd_hist: float,
    volatility_20d: float,
    volume_zscore: float,
    intraday_range_pct: float,
) -> dict[str, Any]:
    """Predict next-day Up/Down direction and implied closing price from technical indicators."""
    logreg: LogisticRegressionModel = model_bundle["logistic_regression"]
    ridge_ret: RidgeRegressionModel = model_bundle["ridge_regression"]

    X_row = np.array(
        [
            [
                daily_return_pct,
                return_lag_1,
                return_lag_2,
                return_lag_5,
                ma_ratio_20,
                ma_spread,
                rsi_14,
                macd_hist,
                volatility_20d,
                volume_zscore,
                intraday_range_pct,
            ]
        ],
        dtype=float,
    )
    prob_up = float(logreg.predict_proba(X_row)[0])
    pred_ret_pct = float(np.clip(ridge_ret.predict(X_row)[0], -8.0, 8.0))
    pred_close = current_close * (1.0 + pred_ret_pct / 100.0)

    return {
        "predicted_direction": "Bullish (Up)" if prob_up >= 0.5 else "Bearish (Down)",
        "probability_up": round(prob_up, 4),
        "predicted_return_pct": round(pred_ret_pct, 3),
        "predicted_next_close": round(pred_close, 2),
    }
