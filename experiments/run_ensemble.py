"""
experiments/run_ensemble.py
============================
Train A3 with seeds 42, 43, 44 then average test predictions.

Usage:
    python experiments/run_ensemble.py
"""

import sys
import os
import json
import subprocess
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.config import load_config
from utils.seed import set_seed
from training.train import temporal_split, build_model
from data.loaders.dataset import TimeSeriesTextDataset
from torch.utils.data import DataLoader

MEMBER_CONFIGS = [
    'experiments/configs/v3_ens_s42_gold.yaml',
    'experiments/configs/v3_ens_s43_gold.yaml',
    'experiments/configs/v3_ens_s44_gold.yaml',
]
SEEDS = [42, 43, 44]
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
RESULTS_DIR = 'experiments/results'
CHECKPOINT_DIR = 'experiments/checkpoints'


def train_member(config_path: str) -> None:
    """Train one ensemble member via subprocess (isolated MLflow context)."""
    print(f"\n{'='*60}")
    print(f"Training: {config_path}")
    print(f"{'='*60}")
    result = subprocess.run(
        [sys.executable, 'training/train.py', '--config', config_path],
        check=True,
    )
    return result.returncode == 0


def get_test_predictions(config_path: str, device: str) -> np.ndarray:
    """Load a trained checkpoint and return raw normalized test predictions."""
    cfg = load_config(config_path)
    set_seed(cfg.experiment.seed)

    df = pd.read_csv('data/processed/gold_final.csv', parse_dates=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    train_df, _, test_df = temporal_split(df, cfg.data.train_ratio, cfg.data.val_ratio)

    train_ds = TimeSeriesTextDataset(
        df=train_df,
        seq_len=cfg.data.history_len,
        pred_len=cfg.data.forecast_len,
        scaler=None,
        use_text_window=getattr(cfg.data, 'use_text_window', False),
    )
    test_ds = TimeSeriesTextDataset(
        df=test_df,
        seq_len=cfg.data.history_len,
        pred_len=cfg.data.forecast_len,
        scaler=train_ds.scaler,
        use_text_window=getattr(cfg.data, 'use_text_window', False),
    )

    model, use_text = build_model(cfg, device)
    ckpt_path = os.path.join(CHECKPOINT_DIR, f"{cfg.experiment.name}_best.pt")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    test_loader = DataLoader(test_ds, batch_size=cfg.training.batch_size,
                             shuffle=False, num_workers=0)
    all_preds, all_trues = [], []
    with torch.no_grad():
        for batch in test_loader:
            x = batch['x'].to(device)
            output = model(x, None, None, None, batch['text']) if use_text \
                     else model(x, None, None, None)
            pred = output[0] if isinstance(output, tuple) else output
            all_preds.append(pred.cpu().numpy())
            all_trues.append(batch['y'].numpy())

    preds = np.concatenate(all_preds, axis=0)   # [N, pred_len, n_vars]
    trues = np.concatenate(all_trues, axis=0)
    return preds, trues, train_ds.scaler


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Step 1: Train all members ─────────────────────────────────────────────
    for cfg_path in MEMBER_CONFIGS:
        train_member(cfg_path)

    # ── Step 2: Collect test predictions from each member ────────────────────
    all_member_preds = []
    trues = None
    scaler = None

    for cfg_path in MEMBER_CONFIGS:
        preds, trues, scaler = get_test_predictions(cfg_path, DEVICE)
        all_member_preds.append(preds)
        print(f"  Collected preds from {cfg_path}  shape={preds.shape}")

    # ── Step 3: Average predictions (in normalised space) ────────────────────
    ensemble_preds = np.mean(all_member_preds, axis=0)   # [N, pred_len, n_vars]

    # ── Step 4: Inverse transform ─────────────────────────────────────────────
    N, pred_len, n_vars = ensemble_preds.shape

    preds_inv = scaler.inverse_transform(
        ensemble_preds.reshape(-1, n_vars)
    ).reshape(N, pred_len, n_vars)

    trues_inv = scaler.inverse_transform(
        trues.reshape(-1, n_vars)
    ).reshape(N, pred_len, n_vars)

    # ── Step 5: Compute metrics ───────────────────────────────────────────────
    mse  = float(np.mean((preds_inv - trues_inv) ** 2))
    mae  = float(np.mean(np.abs(preds_inv - trues_inv)))
    rmse = float(np.sqrt(mse))
    mape = float(np.mean(
        np.abs((preds_inv - trues_inv) / np.clip(np.abs(trues_inv), 1e-8, None))
    ) * 100)

    print(f"\n{'='*50}")
    print(f"  ENSEMBLE RESULTS (3 seeds: 42, 43, 44)")
    print(f"{'='*50}")
    print(f"  MSE  : {mse:.6f}")
    print(f"  MAE  : {mae:.6f}")
    print(f"  RMSE : {rmse:.6f}")
    print(f"  MAPE : {mape:.4f}%")
    print(f"{'='*50}")

    # ── Step 6: Save JSON ─────────────────────────────────────────────────────
    results = {
        'experiment': 'v3_ensemble_gold',
        'dataset': 'gold_price',
        'n_members': len(MEMBER_CONFIGS),
        'seeds': SEEDS,
        'metrics': {
            'test_MSE': mse, 'test_MAE': mae,
            'test_RMSE': rmse, 'test_MAPE': mape,
        },
    }
    json_path = os.path.join(RESULTS_DIR, 'v3_ensemble_gold_results.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"[Results] Saved: {json_path}")

    # ── Step 7: Prediction plot ────────────────────────────────────────────────
    n_steps = min(84, N)
    pred_series = preds_inv[:n_steps, -1, 0]
    true_series = trues_inv[:n_steps, -1, 0]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(true_series, label='Actual',    color='steelblue',  linewidth=1.5)
    ax.plot(pred_series, label='Predicted', color='darkorange',
            linewidth=1.5, linestyle='--')
    ax.set_title('v3_ensemble_gold (3-seed avg) — Test Set: Actual vs Predicted '
                 '(Gold Price USD/oz)', fontsize=13)
    ax.set_xlabel('Test Step')
    ax.set_ylabel('Gold Price (USD/oz)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, 'v3_ensemble_gold_predictions.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved: {plot_path}")


if __name__ == '__main__':
    main()
