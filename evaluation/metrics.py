"""
evaluation/metrics.py
=====================
Metric computation functions for time series forecasting evaluation.

All functions expect numpy arrays that have already been inverse-transformed
back to the original price scale (e.g. Gold in USD/oz, Forex as exchange rates).

Shapes accepted: any broadcastable numpy array — typically [n_samples, pred_len, n_vars].
"""

import numpy as np


def compute_mse(preds: np.ndarray, trues: np.ndarray) -> float:
    return float(np.mean((preds - trues) ** 2))


def compute_mae(preds: np.ndarray, trues: np.ndarray) -> float:
    return float(np.mean(np.abs(preds - trues)))


def compute_rmse(preds: np.ndarray, trues: np.ndarray) -> float:
    return float(np.sqrt(compute_mse(preds, trues)))


def compute_mape(preds: np.ndarray, trues: np.ndarray, eps: float = 1e-8) -> float:
    return float(
        np.mean(np.abs((preds - trues) / np.clip(np.abs(trues), eps, None))) * 100
    )


def compute_all_metrics(preds: np.ndarray, trues: np.ndarray) -> dict:
    """
    Compute MSE, MAE, RMSE, MAPE in one call.

    Args:
        preds: inverse-scaled predictions [n_samples, pred_len, n_vars]
        trues: inverse-scaled ground truth [n_samples, pred_len, n_vars]

    Returns:
        dict with keys 'MSE', 'MAE', 'RMSE', 'MAPE'
    """
    return {
        'MSE':  compute_mse(preds, trues),
        'MAE':  compute_mae(preds, trues),
        'RMSE': compute_rmse(preds, trues),
        'MAPE': compute_mape(preds, trues),
    }
