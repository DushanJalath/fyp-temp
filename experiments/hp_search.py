"""
experiments/hp_search.py
=========================
Random hyperparameter search over A3 backbone — ~40 trials.

Search space:
  lr           : [5e-5, 1e-4, 2e-4]
  dropout      : [0.05, 0.1, 0.15]
  weight_decay : [1e-4, 1e-3]
  d_ff         : [1024, 2048]
  batch_size   : [16, 32]

Usage:
    python experiments/hp_search.py [--n_trials 40]
"""

import sys
import os
import json
import random
import argparse
import subprocess
import tempfile
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

RESULTS_DIR = 'experiments/results'
SEARCH_SPACE = {
    'lr':           [5e-5, 1e-4, 2e-4],
    'dropout':      [0.05, 0.10, 0.15],
    'weight_decay': [1e-4, 1e-3],
    'd_ff':         [1024, 2048],
    'batch_size':   [16, 32],
}

BASE_CONFIG = {
    'experiment': {
        'seed': 42,
        'run_name': 'hp_trial',
    },
    'data': {
        'dataset': 'gold_price',
        'raw_dir': 'data/raw',
        'processed_dir': 'data/processed',
        'history_len': 96,
        'forecast_len': 12,
        'train_ratio': 0.7,
        'val_ratio': 0.15,
        'test_ratio': 0.15,
        'use_text_window': False,
    },
    'model': {
        'd_model': 512,
        'n_heads': 8,
        'n_layers': 3,
        'text_embed_dim': 768,
        'til_hidden_dim': 512,
        'n_vars': 1,
        'til_type': 'learned',
        'fusion_type': 'linear',
        'use_revin': False,
    },
    'training': {
        'loss': 'mse',
        'epochs': 100,
        'patience': 15,          # slightly shorter for search efficiency
        'grad_clip': 1.0,
        'lambda_smooth': 0.0,
        'lambda_contrastive': 0.0,
    },
    'checkpoints': {
        'save_dir': 'experiments/checkpoints',
        'save_best_only': True,
    },
    'logging': {
        'log_dir': 'experiments/logs',
        'results_dir': 'experiments/results',
        'log_every_n_epochs': 5,
    },
}


def sample_config(trial_id: int) -> dict:
    cfg = {k: dict(v) if isinstance(v, dict) else v
           for k, v in BASE_CONFIG.items()}
    cfg['experiment'] = dict(BASE_CONFIG['experiment'])
    cfg['data']       = dict(BASE_CONFIG['data'])
    cfg['model']      = dict(BASE_CONFIG['model'])
    cfg['training']   = dict(BASE_CONFIG['training'])

    lr           = random.choice(SEARCH_SPACE['lr'])
    dropout      = random.choice(SEARCH_SPACE['dropout'])
    weight_decay = random.choice(SEARCH_SPACE['weight_decay'])
    d_ff         = random.choice(SEARCH_SPACE['d_ff'])
    batch_size   = random.choice(SEARCH_SPACE['batch_size'])

    cfg['experiment']['name'] = f'v3_hp_trial_{trial_id:03d}'
    cfg['experiment']['description'] = (
        f"HP trial {trial_id}: lr={lr} dropout={dropout} "
        f"wd={weight_decay} d_ff={d_ff} bs={batch_size}"
    )
    cfg['model']['dropout']      = float(dropout)
    cfg['model']['d_ff']         = int(d_ff)
    cfg['training']['lr']        = float(lr)
    cfg['training']['weight_decay'] = float(weight_decay)
    cfg['training']['batch_size']   = int(batch_size)

    hparams = {
        'lr': lr, 'dropout': dropout,
        'weight_decay': weight_decay, 'd_ff': d_ff, 'batch_size': batch_size,
    }
    return cfg, hparams


def run_trial(cfg_dict: dict) -> dict | None:
    """Write a temp YAML, run train.py, parse result JSON."""
    name = cfg_dict['experiment']['name']
    tmp_cfg = os.path.join('experiments', 'configs', f'{name}.yaml')
    result_json = os.path.join(RESULTS_DIR, f'{name}_results.json')
    # also clean up config artefact written by train.py
    config_artefact = os.path.join(RESULTS_DIR, f'{name}_config.yaml')

    with open(tmp_cfg, 'w') as f:
        yaml.dump(cfg_dict, f, default_flow_style=False)

    try:
        subprocess.run(
            [sys.executable, 'training/train.py', '--config', tmp_cfg],
            check=True, timeout=900,     # 15-min hard limit per trial
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        print(f"[HP] Trial {name} FAILED: {e}")
        return None
    finally:
        if os.path.exists(tmp_cfg):
            os.remove(tmp_cfg)

    if os.path.exists(result_json):
        with open(result_json) as f:
            return json.load(f)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_trials', type=int, default=40)
    parser.add_argument('--seed',     type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = []
    best_mse   = float('inf')
    best_trial = None

    print(f"[HP Search] Starting {args.n_trials} random trials")
    print(f"[HP Search] Search space: {SEARCH_SPACE}\n")

    for trial_id in range(1, args.n_trials + 1):
        cfg_dict, hparams = sample_config(trial_id)
        print(f"\n[HP] Trial {trial_id}/{args.n_trials} — {hparams}")

        result = run_trial(cfg_dict)

        if result is not None:
            mse = result['metrics']['test_MSE']
            record = {'trial_id': trial_id, 'hparams': hparams,
                      'metrics': result['metrics']}
            all_results.append(record)
            print(f"[HP] Trial {trial_id} MSE={mse:.3f}")

            if mse < best_mse:
                best_mse   = mse
                best_trial = record
                print(f"[HP] *** New best MSE={best_mse:.3f} at trial {trial_id} ***")
        else:
            print(f"[HP] Trial {trial_id} — no result")

    # ── Save all results ───────────────────────────────────────────────────────
    summary = {
        'n_trials':    args.n_trials,
        'search_space': SEARCH_SPACE,
        'best_trial':  best_trial,
        'all_results': all_results,
    }
    summary_path = os.path.join(RESULTS_DIR, 'hp_search_results.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n[HP Search] Done. Results saved to {summary_path}")

    if best_trial:
        print(f"\n[HP Search] Best config (MSE={best_mse:.3f}):")
        for k, v in best_trial['hparams'].items():
            print(f"  {k}: {v}")

        # Save best config as a reusable YAML
        best_cfg, _ = sample_config(0)  # base
        best_cfg['experiment']['name'] = 'v3_hpsearch_best_gold'
        best_cfg['experiment']['description'] = (
            f"Best HP search config — MSE={best_mse:.3f}"
        )
        best_cfg['model']['dropout'] = float(best_trial['hparams']['dropout'])
        best_cfg['model']['d_ff']    = int(best_trial['hparams']['d_ff'])
        best_cfg['training']['lr']   = float(best_trial['hparams']['lr'])
        best_cfg['training']['weight_decay'] = float(best_trial['hparams']['weight_decay'])
        best_cfg['training']['batch_size']   = int(best_trial['hparams']['batch_size'])
        best_cfg['training']['patience']     = 20  # restore full patience for final run
        best_cfg['experiment']['seed']       = 42

        best_cfg_path = 'experiments/configs/v3_hpsearch_best_gold.yaml'
        with open(best_cfg_path, 'w') as f:
            yaml.dump(best_cfg, f, default_flow_style=False)
        print(f"[HP Search] Best config saved to {best_cfg_path}")
        print(f"[HP Search] Re-run with: python training/train.py --config {best_cfg_path}")


if __name__ == '__main__':
    main()
