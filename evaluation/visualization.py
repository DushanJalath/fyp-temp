"""
evaluation/visualization.py
===========================
TIL influence weight visualisation for MMiTransformerV2.

Generates four thesis-quality figures:
  1. til_news_vs_nonews.png      — average influence profile: news vs no-news (bar chart)
  2. til_average_profile.png     — mean ± std line plot with uniform reference
  3. til_individual_examples.png — individual sample profiles (bar charts)
  4. til_heatmap.png             — heatmap of all test samples sorted by type

Usage:
    python -m evaluation.visualization
    python -m evaluation.visualization \
        --config     experiments/configs/proposed_gold_a3.yaml \
        --checkpoint experiments/checkpoints/mm_itransformer_v2_gold_best.pt \
        --output     experiments/results/til_figures
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')   # non-interactive backend; safe for scripts
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from types import SimpleNamespace

from utils.config import load_config
from data.loaders.dataset import TimeSeriesTextDataset


STEP_LABELS = [f"t+{i}" for i in range(1, 13)]
STEPS       = np.arange(1, 13)

# Colour palette
C_NEWS    = '#1565C0'   # deep blue  — news events
C_NONEWS  = '#E65100'   # deep orange — no-news
C_UNIFORM = '#9E9E9E'   # grey — uniform reference


# ─────────────────────────────────────────────────────────────────────────────
# Data collection
# ─────────────────────────────────────────────────────────────────────────────

def collect_til_weights(config_path: str, checkpoint_path: str, device: str = None):
    """
    Load the proposed model and collect TIL weights + texts for every test sample.

    Returns:
        weights_all : np.ndarray [n_test_samples, pred_len]
        texts_all   : list[str]
        test_ds     : TimeSeriesTextDataset
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    cfg = load_config(config_path)

    dataset_name = cfg.data.dataset.lower()
    data_path_map = {
        'gold_price': 'data/processed/gold_final.csv',
        'forex':      'data/processed/forex_final.csv',
    }
    if dataset_name not in data_path_map:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    df = (
        pd.read_csv(data_path_map[dataset_name], parse_dates=['Date'])
          .sort_values('Date').reset_index(drop=True)
    )
    n         = len(df)
    train_end = int(n * cfg.data.train_ratio)
    val_end   = int(n * (cfg.data.train_ratio + cfg.data.val_ratio))

    train_df = df.iloc[:train_end].reset_index(drop=True)
    test_df  = df.iloc[val_end:].reset_index(drop=True)

    train_ds = TimeSeriesTextDataset(
        train_df, cfg.data.history_len, cfg.data.forecast_len, scaler=None
    )
    test_ds = TimeSeriesTextDataset(
        test_df, cfg.data.history_len, cfg.data.forecast_len, scaler=train_ds.scaler
    )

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
    model = MMiTransformerV2(model_cfg).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    print(f"  Loaded: {checkpoint_path}")

    loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    weights_list: list = []
    texts_list:   list = []

    with torch.no_grad():
        for batch in loader:
            x     = batch['x'].to(device)
            texts = batch['text']
            _, w  = model(x, None, None, None, texts)
            weights_list.append(w.cpu().numpy())
            texts_list.extend(texts)

    weights_all = np.concatenate(weights_list, axis=0)
    return weights_all, texts_list, test_ds


def _is_news(text: str) -> bool:
    return text.strip().lower() != 'no news'


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 — News vs No-news bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_news_vs_nonews(weights_all: np.ndarray, texts_all: list, output_dir: str) -> str:
    """
    Side-by-side bar charts: average TIL profile for news days vs no-news days.
    """
    news_mask    = np.array([_is_news(t) for t in texts_all])
    n_news       = news_mask.sum()
    n_no_news    = (~news_mask).sum()

    avg_news    = weights_all[news_mask].mean(axis=0)    if n_news    > 0 else np.zeros(12)
    avg_no_news = weights_all[~news_mask].mean(axis=0)   if n_no_news > 0 else np.zeros(12)

    x = np.arange(12)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    fig.suptitle(
        'Learned Temporal Influence Profiles: News vs No-News Events',
        fontsize=14, fontweight='bold', y=1.01
    )

    for ax, avg, label, color, n in [
        (axes[0], avg_news,    f'News Days (n={n_news})',       C_NEWS,   n_news),
        (axes[1], avg_no_news, f'No-News Days (n={n_no_news})', C_NONEWS, n_no_news),
    ]:
        ax.bar(x, avg, color=color, alpha=0.82, edgecolor='white', linewidth=0.5)
        ax.axhline(0.5, color=C_UNIFORM, linestyle='--', linewidth=1, alpha=0.6,
                   label='Uniform reference (0.5)')
        ax.set_title(label, fontsize=12, fontweight='bold', pad=8)
        ax.set_xlabel('Forecast Step', fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(STEP_LABELS, rotation=45, ha='right', fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.grid(axis='y', alpha=0.3)
        ax.legend(fontsize=9)

    axes[0].set_ylabel('Average TIL Influence Weight', fontsize=11)

    plt.tight_layout()
    path = os.path.join(output_dir, 'til_news_vs_nonews.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — Average profile line plot with ±std band
# ─────────────────────────────────────────────────────────────────────────────

def plot_average_profile(weights_all: np.ndarray, texts_all: list, output_dir: str) -> str:
    """
    Mean ± std influence profile across test set. Overlays news and no-news groups.
    """
    news_mask = np.array([_is_news(t) for t in texts_all])

    fig, ax = plt.subplots(figsize=(10, 5))

    def _plot_group(mask, label, color):
        if mask.sum() == 0:
            return
        group = weights_all[mask]
        mean  = group.mean(axis=0)
        std   = group.std(axis=0)
        ax.plot(STEPS, mean, marker='o', markersize=5, color=color,
                linewidth=2.5, label=label, zorder=3)
        ax.fill_between(STEPS, mean - std, mean + std, alpha=0.15, color=color)

    _plot_group(news_mask,  'News days',    C_NEWS)
    _plot_group(~news_mask, 'No-news days', C_NONEWS)

    ax.axhline(0.5, color=C_UNIFORM, linestyle='--', linewidth=1.5, alpha=0.7,
               label='Uniform reference (fixed alignment)')

    ax.set_xlabel('Forecast Horizon Step', fontsize=12)
    ax.set_ylabel('Mean TIL Influence Weight', fontsize=12)
    ax.set_title(
        'Temporal Influence Profile — TIL Module (Test Set, mean ± std)',
        fontsize=13, fontweight='bold'
    )
    ax.set_xticks(STEPS)
    ax.set_xticklabels(STEP_LABELS)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'til_average_profile.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — Individual sample examples
# ─────────────────────────────────────────────────────────────────────────────

def plot_individual_examples(
    weights_all: np.ndarray,
    texts_all:   list,
    output_dir:  str,
    n_examples:  int = 6,
) -> str:
    """
    Bar charts for n_examples individual samples — mix of news and no-news.
    Samples are chosen at evenly-spaced positions in the test set.
    """
    news_mask    = np.array([_is_news(t) for t in texts_all])
    news_idxs    = np.where(news_mask)[0]
    no_news_idxs = np.where(~news_mask)[0]

    n_news_pick    = min(n_examples // 2, len(news_idxs))
    n_no_news_pick = min(n_examples - n_news_pick, len(no_news_idxs))

    chosen_news = (
        news_idxs[np.linspace(0, len(news_idxs) - 1, n_news_pick, dtype=int)]
        if n_news_pick > 0 else []
    )
    chosen_no_news = (
        no_news_idxs[np.linspace(0, len(no_news_idxs) - 1, n_no_news_pick, dtype=int)]
        if n_no_news_pick > 0 else []
    )
    chosen = list(chosen_news) + list(chosen_no_news)
    n_total = len(chosen)

    n_cols = 3
    n_rows = (n_total + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4.5 * n_rows))
    axes_flat = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    for i, idx in enumerate(chosen):
        ax    = axes_flat[i]
        w     = weights_all[idx]
        txt   = texts_all[idx]
        color = C_NEWS if _is_news(txt) else C_NONEWS

        ax.bar(STEPS, w, color=color, alpha=0.82, edgecolor='white', linewidth=0.5)
        ax.axhline(0.5, color=C_UNIFORM, linestyle='--', linewidth=0.9, alpha=0.65)
        ax.set_ylim(0, 1.05)
        ax.set_xticks(STEPS)
        ax.set_xticklabels(STEP_LABELS, rotation=45, ha='right', fontsize=7)

        # Truncate long text for title
        title = (txt[:60] + '…') if len(txt) > 60 else txt
        ax.set_title(title, fontsize=7.5, pad=4)
        ax.grid(axis='y', alpha=0.3)

        # Sum annotation
        ax.text(0.98, 0.95, f'sum={w.sum():.2f}',
                transform=ax.transAxes, fontsize=7,
                ha='right', va='top', color='dimgray')

    for j in range(n_total, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        'Individual TIL Influence Profiles — Sample Examples from Test Set',
        fontsize=13, fontweight='bold', y=1.01
    )
    plt.tight_layout()
    path = os.path.join(output_dir, 'til_individual_examples.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 — Heatmap of all test samples
# ─────────────────────────────────────────────────────────────────────────────

def plot_heatmap(
    weights_all: np.ndarray,
    texts_all:   list,
    output_dir:  str,
    max_samples: int = 200,
) -> str:
    """
    Heatmap: rows = test samples, columns = forecast steps (t+1 … t+12).
    News samples come first (sorted by peak step), then no-news.
    A dashed blue line separates the two groups.
    """
    news_mask    = np.array([_is_news(t) for t in texts_all])
    news_idxs    = np.where(news_mask)[0]
    no_news_idxs = np.where(~news_mask)[0]

    # Sort news samples by the step with peak influence
    if len(news_idxs) > 0:
        peaks       = weights_all[news_idxs].argmax(axis=1)
        news_sorted = news_idxs[np.argsort(peaks)]
    else:
        news_sorted = np.array([], dtype=int)

    sorted_all = np.concatenate([news_sorted, no_news_idxs])[:max_samples]
    w_sorted   = weights_all[sorted_all]
    n_show     = len(sorted_all)
    sep_row    = min(len(news_sorted), max_samples)

    fig_h = max(5, n_show * 0.055)
    fig, ax = plt.subplots(figsize=(10, fig_h))

    im = ax.imshow(
        w_sorted,
        aspect='auto',
        cmap='YlOrRd',
        vmin=0, vmax=1,
        interpolation='nearest',
    )

    # Separator between news and no-news regions
    if 0 < sep_row < n_show:
        ax.axhline(sep_row - 0.5, color='#1565C0', linewidth=1.5,
                   linestyle='--', alpha=0.8, label='News / No-news boundary')
        ax.text(-0.5, sep_row / 2, 'News',
                fontsize=8, color=C_NEWS, va='center', ha='right', clip_on=False)
        ax.text(-0.5, sep_row + (n_show - sep_row) / 2, 'No-news',
                fontsize=8, color=C_NONEWS, va='center', ha='right', clip_on=False)

    ax.set_xticks(np.arange(12))
    ax.set_xticklabels(STEP_LABELS, rotation=45, ha='right', fontsize=9)
    ax.set_xlabel('Forecast Step', fontsize=11)
    ax.set_ylabel('Test Sample Index', fontsize=11)
    ax.set_title(
        f'TIL Influence Weight Heatmap — Test Set (n={n_show}, sorted by event type)',
        fontsize=12, fontweight='bold', pad=8,
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cbar.set_label('TIL Weight', fontsize=10)

    plt.tight_layout()
    path = os.path.join(output_dir, 'til_heatmap.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def generate_all_figures(
    config_path:     str,
    checkpoint_path: str,
    output_dir:      str  = 'experiments/results/til_figures',
    device:          str  = None,
) -> list:
    """
    Collect TIL weights from the test set and generate all four figures.

    Returns list of saved PNG file paths.
    """
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'═'*60}")
    print(f"  TIL Visualisation")
    print(f"{'═'*60}")

    weights_all, texts_all, _ = collect_til_weights(config_path, checkpoint_path, device)

    n_news    = sum(1 for t in texts_all if _is_news(t))
    n_no_news = len(texts_all) - n_news

    print(f"  Test samples : {len(texts_all)} total | {n_news} news | {n_no_news} no-news")
    print(f"  Weight stats : "
          f"mean={weights_all.mean():.4f}  "
          f"std={weights_all.std():.4f}  "
          f"min={weights_all.min():.4f}  "
          f"max={weights_all.max():.4f}")
    print(f"\nGenerating figures → {output_dir}")

    paths = []
    paths.append(plot_news_vs_nonews(weights_all, texts_all, output_dir))
    paths.append(plot_average_profile(weights_all, texts_all, output_dir))
    paths.append(plot_individual_examples(weights_all, texts_all, output_dir))
    paths.append(plot_heatmap(weights_all, texts_all, output_dir))

    print(f"\nAll {len(paths)} figures saved.")
    return paths


def main():
    parser = argparse.ArgumentParser(description='Visualise TIL influence weights')
    parser.add_argument(
        '--config',
        type=str,
        default='experiments/configs/proposed_gold_a3.yaml',
        help='Config used to train the model',
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='experiments/checkpoints/mm_itransformer_v2_gold_best.pt',
        help='Path to the .pt checkpoint',
    )
    parser.add_argument(
        '--output',
        type=str,
        default='experiments/results/til_figures',
        help='Directory to save figures',
    )
    parser.add_argument('--device', type=str, default=None)
    args = parser.parse_args()

    generate_all_figures(args.config, args.checkpoint, args.output, args.device)


if __name__ == '__main__':
    main()
