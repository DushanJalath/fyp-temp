"""
evaluation/ablation.py
======================
Run all ablation experiments and produce a comparison table.

Skips experiments whose checkpoints do not yet exist.

Usage:
    python -m evaluation.ablation                   # Gold (default)
    python -m evaluation.ablation --dataset forex
    python -m evaluation.ablation --dataset both
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import argparse
import json

from evaluation.evaluate import run_evaluation


# ─────────────────────────────────────────────────────────────────────────────
# Ablation definitions
# Each entry: id, human-readable label, config path, checkpoint path.
#
# Checkpoint path is specified explicitly (not derived from config name)
# because the A3 checkpoint was created before the config rename.
# ─────────────────────────────────────────────────────────────────────────────

GOLD_ABLATIONS = [
    {
        'id':         'A1',
        'label':      'A1: iTransformer (no text)',
        'config':     'experiments/configs/baseline.yaml',
        'checkpoint': 'experiments/checkpoints/itransformer_baseline_best.pt',
    },
    {
        'id':         'A2',
        'label':      'A2: MM-iTransformer (fixed alignment)',
        'config':     'experiments/configs/mm_itransformer.yaml',
        'checkpoint': 'experiments/checkpoints/mm_itransformer_baseline_best.pt',
    },
    {
        'id':         'A3',
        'label':      'A3: TIL without smoothness (proposed)',
        'config':     'experiments/configs/proposed_gold_a3.yaml',
        'checkpoint': 'experiments/checkpoints/mm_itransformer_v2_gold_best.pt',
    },
    {
        'id':         'A4',
        'label':      'A4: TIL + smoothness λ=0.001',
        'config':     'experiments/configs/proposed_gold.yaml',
        'checkpoint': 'experiments/checkpoints/mm_itransformer_v2_gold_a4_best.pt',
    },
]

FOREX_ABLATIONS = [
    {
        'id':         'A1',
        'label':      'A1: iTransformer (no text)',
        'config':     'experiments/configs/baseline_forex.yaml',
        'checkpoint': 'experiments/checkpoints/itransformer_baseline_forex_best.pt',
    },
    {
        'id':         'A2',
        'label':      'A2: MM-iTransformer (fixed alignment)',
        'config':     'experiments/configs/mm_itransformer_forex.yaml',
        'checkpoint': 'experiments/checkpoints/mm_itransformer_baseline_forex_best.pt',
    },
    {
        'id':         'A3',
        'label':      'A3: TIL without smoothness (proposed)',
        'config':     'experiments/configs/proposed_forex.yaml',
        'checkpoint': 'experiments/checkpoints/mm_itransformer_v2_forex_best.pt',
    },
]


# ─────────────────────────────────────────────────────────────────────────────

def run_ablation_study(ablation_list: list, device: str = None) -> dict:
    """
    Evaluate all models in ablation_list.
    Returns {label: metrics_dict} — None for skipped entries.
    """
    results = {}

    for entry in ablation_list:
        label = entry['label']
        ckpt  = entry['checkpoint']
        cfg   = entry['config']

        print(f"\n{'─'*60}")
        print(f"  {entry['id']}: {label}")
        print(f"{'─'*60}")

        if not os.path.exists(ckpt):
            print(f"  [SKIP] Checkpoint not found: {ckpt}")
            results[label] = None
            continue

        try:
            metrics, _, _, _ = run_evaluation(cfg, ckpt, device=device, verbose=True)
            results[label] = metrics
        except Exception as exc:
            print(f"  [ERROR] {exc}")
            results[label] = None

    return results


def print_comparison_table(results: dict, dataset_label: str = ""):
    """Pretty-print ablation comparison table with % improvements."""
    w = 42
    print(f"\n{'═'*(w + 46)}")
    print(f"  ABLATION STUDY RESULTS  {dataset_label}")
    print(f"{'═'*(w + 46)}")
    print(f"  {'Model':<{w}} {'MSE':>10} {'MAE':>10} {'RMSE':>10} {'MAPE':>9}")
    print(f"  {'─'*w} {'─'*10} {'─'*10} {'─'*10} {'─'*9}")

    baseline_mse = None

    for label, metrics in results.items():
        if metrics is None:
            print(f"  {label:<{w}} {'—':>10} {'—':>10} {'—':>10} {'—':>9}")
            continue

        mse  = metrics['MSE']
        mae  = metrics['MAE']
        rmse = metrics['RMSE']
        mape = metrics['MAPE']

        if baseline_mse is None:
            baseline_mse = mse
            delta = ""
        else:
            pct   = (baseline_mse - mse) / baseline_mse * 100
            delta = f"  ({pct:+.1f}%)"

        print(f"  {label:<{w}} {mse:>10.4f} {mae:>10.4f} {rmse:>10.4f} {mape:>8.3f}%{delta}")

    print(f"{'═'*(w + 46)}")

    valid = {k: v for k, v in results.items() if v is not None}
    if valid:
        best_label = min(valid, key=lambda k: valid[k]['MSE'])
        best_mse   = valid[best_label]['MSE']
        print(f"\n  Best model : {best_label}")
        print(f"  Best MSE   : {best_mse:.4f}")

        # Improvement of best over baseline (A1)
        a1_label = next(iter(valid))
        if best_label != a1_label:
            a1_mse  = valid[a1_label]['MSE']
            pct_imp = (a1_mse - best_mse) / a1_mse * 100
            print(f"  Improvement over {a1_label}: {pct_imp:.1f}% MSE reduction")


def save_results(results: dict, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved → {output_path}")


def _run_dataset(ablations: list, dataset_label: str, device: str, output_path: str):
    results = run_ablation_study(ablations, device=device)
    print_comparison_table(results, dataset_label)
    save_results(results, output_path)
    return results


def main():
    parser = argparse.ArgumentParser(description='Run ablation study')
    parser.add_argument('--dataset', choices=['gold', 'forex', 'both'], default='gold',
                        help='Which dataset to evaluate')
    parser.add_argument('--device', type=str, default=None,
                        help='cuda or cpu (auto-detected if omitted)')
    args = parser.parse_args()

    if args.dataset in ('gold', 'both'):
        _run_dataset(
            GOLD_ABLATIONS,
            dataset_label='— Gold Dataset',
            device=args.device,
            output_path='experiments/results/ablation_gold.json',
        )

    if args.dataset in ('forex', 'both'):
        _run_dataset(
            FOREX_ABLATIONS,
            dataset_label='— Forex Dataset',
            device=args.device,
            output_path='experiments/results/ablation_forex.json',
        )


if __name__ == '__main__':
    main()
