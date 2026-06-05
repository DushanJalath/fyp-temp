"""
evaluation/evaluate.py
======================
Evaluation pipeline: load model from config + checkpoint, run on test set,
compute metrics in the original price scale.

Usage:
    python -m evaluation.evaluate \
        --config  experiments/configs/proposed_gold_a3.yaml \
        --checkpoint experiments/checkpoints/mm_itransformer_v2_gold_best.pt

    # Auto-discovers checkpoint from config experiment name if --checkpoint omitted:
    python -m evaluation.evaluate --config experiments/configs/baseline.yaml
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from types import SimpleNamespace

from utils.config import load_config
from data.loaders.dataset import TimeSeriesTextDataset
from evaluation.metrics import compute_all_metrics


# ─────────────────────────────────────────────────────────────────────────────

def _temporal_split(df: pd.DataFrame, train_ratio: float, val_ratio: float):
    n         = len(df)
    train_end = int(n * train_ratio)
    val_end   = int(n * (train_ratio + val_ratio))
    return (
        df.iloc[:train_end].reset_index(drop=True),
        df.iloc[train_end:val_end].reset_index(drop=True),
        df.iloc[val_end:].reset_index(drop=True),
    )


def build_model_from_config(cfg, device: str):
    """
    Re-instantiate a model from its YAML config.
    Returns (model, use_text) using the same routing logic as train.py.
    """
    exp_name = cfg.experiment.name.lower()

    if 'v2' in exp_name or 'proposed' in exp_name or 'til' in exp_name:
        from models.proposed.mm_itransformer_v2 import MMiTransformerV2
        model_cfg = SimpleNamespace(
            seq_len        = cfg.data.history_len,
            pred_len       = cfg.data.forecast_len,
            d_model        = cfg.model.d_model,
            n_heads        = cfg.model.n_heads,
            e_layers       = cfg.model.n_layers,
            d_ff           = cfg.model.d_ff,
            dropout        = cfg.model.dropout,
            activation     = 'gelu',
            embed          = 'timeF',
            freq           = 'd',
            factor         = 1,
            text_embed_dim = getattr(cfg.model, 'text_embed_dim', 768),
            til_hidden_dim = getattr(cfg.model, 'til_hidden_dim', 256),
            finbert_model  = 'ProsusAI/finbert',
            device         = device,
        )
        return MMiTransformerV2(model_cfg).to(device), True

    elif 'mm' in exp_name:
        from models.baseline.mm_itransformer.model import MMiTrasnformer
        model_cfg = SimpleNamespace(
            seq_len        = cfg.data.history_len,
            pred_len       = cfg.data.forecast_len,
            d_model        = cfg.model.d_model,
            n_heads        = cfg.model.n_heads,
            e_layers       = cfg.model.n_layers,
            d_ff           = cfg.model.d_ff,
            dropout        = cfg.model.dropout,
            activation     = 'gelu',
            embed          = 'timeF',
            freq           = 'd',
            factor         = 1,
            text_embed_dim = getattr(cfg.model, 'text_embed_dim', 768),
            finbert_model  = 'ProsusAI/finbert',
            device         = device,
        )
        return MMiTrasnformer(model_cfg).to(device), True

    else:
        from models.baseline.iTransformer.model import Model
        model_cfg = SimpleNamespace(
            task_name  = 'short_term_forecast',
            seq_len    = cfg.data.history_len,
            pred_len   = cfg.data.forecast_len,
            d_model    = cfg.model.d_model,
            n_heads    = cfg.model.n_heads,
            e_layers   = cfg.model.n_layers,
            d_ff       = cfg.model.d_ff,
            dropout    = cfg.model.dropout,
            activation = 'gelu',
            embed      = 'timeF',
            freq       = 'd',
            factor     = 1,
        )
        return Model(model_cfg).to(device), False


def run_evaluation(
    config_path:     str,
    checkpoint_path: str  = None,
    device:          str  = None,
    batch_size:      int  = None,
    verbose:         bool = True,
):
    """
    Full evaluation pipeline: load → infer → inverse-scale → compute metrics.

    Args:
        config_path     : Path to YAML config used during training.
        checkpoint_path : Path to .pt checkpoint. Auto-discovered from config if None.
        device          : 'cuda' or 'cpu'. Auto-detected if None.
        batch_size      : Override batch size for inference. Uses config value if None.
        verbose         : Print progress and results.

    Returns:
        metrics   : dict — {'MSE': float, 'MAE': float, 'RMSE': float, 'MAPE': float}
        preds_inv : np.ndarray [n_samples, pred_len, n_vars] — inverse-scaled predictions
        trues_inv : np.ndarray [n_samples, pred_len, n_vars] — inverse-scaled ground truth
        test_ds   : TimeSeriesTextDataset — gives access to scaler, texts, dates
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    cfg = load_config(config_path)

    if checkpoint_path is None:
        ckpt_dir = getattr(cfg.checkpoints, 'save_dir', 'experiments/checkpoints')
        checkpoint_path = os.path.join(ckpt_dir, f"{cfg.experiment.name}_best.pt")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            f"  (derived from experiment name '{cfg.experiment.name}')"
        )

    # ── Load data ──────────────────────────────────────────────────────────
    dataset_name = cfg.data.dataset.lower()
    data_path_map = {
        'gold_price': 'data/processed/gold_final.csv',
        'forex':      'data/processed/forex_final.csv',
    }
    if dataset_name not in data_path_map:
        raise ValueError(f"Unknown dataset: {dataset_name}. Options: {list(data_path_map)}")

    df = (
        pd.read_csv(data_path_map[dataset_name], parse_dates=['Date'])
          .sort_values('Date')
          .reset_index(drop=True)
    )

    train_df, _, test_df = _temporal_split(df, cfg.data.train_ratio, cfg.data.val_ratio)

    # Fit scaler on TRAIN only, apply to TEST — no leakage
    train_ds = TimeSeriesTextDataset(
        train_df, cfg.data.history_len, cfg.data.forecast_len, scaler=None
    )
    test_ds = TimeSeriesTextDataset(
        test_df, cfg.data.history_len, cfg.data.forecast_len, scaler=train_ds.scaler
    )

    bs          = batch_size or cfg.training.batch_size
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=0)

    # ── Build and load model ───────────────────────────────────────────────
    model, use_text = build_model_from_config(cfg, device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    if verbose:
        print(f"  Config      : {config_path}")
        print(f"  Checkpoint  : {checkpoint_path}")
        print(f"  Device      : {device}")
        print(f"  Test samples: {len(test_ds)}")

    # ── Inference ──────────────────────────────────────────────────────────
    all_preds, all_trues = [], []
    with torch.no_grad():
        for batch in test_loader:
            x = batch['x'].to(device)
            if use_text:
                output = model(x, None, None, None, batch['text'])
                pred   = output[0] if isinstance(output, tuple) else output
            else:
                pred = model(x, None, None, None)
            all_preds.append(pred.cpu().numpy())
            all_trues.append(batch['y'].numpy())

    preds = np.concatenate(all_preds, axis=0)  # [n, pred_len, n_vars]
    trues = np.concatenate(all_trues, axis=0)
    n_s, pred_len, n_vars = preds.shape

    # ── Inverse-scale to original price units ──────────────────────────────
    preds_inv = train_ds.scaler.inverse_transform(
        preds.reshape(-1, n_vars)
    ).reshape(n_s, pred_len, n_vars)

    trues_inv = train_ds.scaler.inverse_transform(
        trues.reshape(-1, n_vars)
    ).reshape(n_s, pred_len, n_vars)

    metrics = compute_all_metrics(preds_inv, trues_inv)

    if verbose:
        print(f"  {'─'*44}")
        print(f"  MSE  : {metrics['MSE']:>12.4f}")
        print(f"  MAE  : {metrics['MAE']:>12.4f}")
        print(f"  RMSE : {metrics['RMSE']:>12.4f}")
        print(f"  MAPE : {metrics['MAPE']:>11.4f}%")
        print(f"  {'─'*44}")

    return metrics, preds_inv, trues_inv, test_ds


# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Evaluate a trained model on the test set')
    parser.add_argument('--config',     type=str, required=True,
                        help='Path to YAML config used during training')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to .pt checkpoint (auto-discovered if omitted)')
    parser.add_argument('--device',     type=str, default=None)
    args = parser.parse_args()

    print(f"\n{'═'*50}")
    print(f"  Evaluation")
    print(f"{'═'*50}")
    metrics, _, _, _ = run_evaluation(args.config, args.checkpoint, args.device)
    print(f"\nDone.")


if __name__ == '__main__':
    main()
