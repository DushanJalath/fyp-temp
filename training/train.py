import sys
import os
import argparse
import torch
from torch.utils.data import DataLoader
import mlflow
import pandas as pd 

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.seed import set_seed
from utils.config import load_config, config_to_dict, save_config
from utils.logger import get_logger
from utils.mlflow_setup import init_mlflow, log_config,end_run

from data.loaders.dataset import TimeSeriesTextDataset
from training.trainer import Trainer

logger = get_logger("train", log_dir="experiments/logs")

def temporal_split(df:pd.DataFrame, train_ratio:float, val_ratio: float):
    n=len(df)
    
    train_end = int(n*train_ratio)
    val_end = int(n*(train_ratio+val_ratio))
    
    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].reset_index(drop=True)
    test_df = df.iloc[val_end:].reset_index(drop=True)
    
    logger.info(f"[Split] Total={n} | Train={len(train_df)} | "
                f"Val={len(val_df)} | Test={len(test_df)}")
    logger.info(f"        Train: {train_df['Date'].iloc[0]} → {train_df['Date'].iloc[-1]}")
    logger.info(f"        Val  : {val_df['Date'].iloc[0]}   → {val_df['Date'].iloc[-1]}")
    logger.info(f"        Test : {test_df['Date'].iloc[0]}  → {test_df['Date'].iloc[-1]}")
 
    return train_df, val_df, test_df
 
def build_model(cfg, device:str):
    from types import SimpleNamespace

    exp_name = cfg.experiment.name.lower()

    if 'v3' in exp_name:
        # ── V3: configurable improvements (B1 / C1 / F3) ─────────────────
        from models.proposed.mm_itransformer_v3 import MMiTransformerV3

        model_cfg = SimpleNamespace(
            seq_len                 = cfg.data.history_len,
            pred_len                = cfg.data.forecast_len,
            d_model                 = cfg.model.d_model,
            n_heads                 = cfg.model.n_heads,
            e_layers                = cfg.model.n_layers,
            d_ff                    = cfg.model.d_ff,
            dropout                 = cfg.model.dropout,
            activation              = 'gelu',
            embed                   = 'timeF',
            freq                    = 'd',
            factor                  = 1,
            text_embed_dim          = getattr(cfg.model, 'text_embed_dim', 768),
            til_hidden_dim          = getattr(cfg.model, 'til_hidden_dim', 256),
            n_vars                  = getattr(cfg.model, 'n_vars', 1),
            til_type                = getattr(cfg.model, 'til_type', 'learned'),
            fusion_type             = getattr(cfg.model, 'fusion_type', 'linear'),
            use_revin               = getattr(cfg.model, 'use_revin', False),
            unfreeze_finbert_layers = getattr(cfg.model, 'unfreeze_finbert_layers', 0),
            finbert_model           = 'ProsusAI/finbert',
            device                  = device,
        )

        model    = MMiTransformerV3(model_cfg)
        use_text = True
        logger.info(f"[Build] Model: MMiTransformerV3  "
                    f"til={model_cfg.til_type}  "
                    f"fusion={model_cfg.fusion_type}  "
                    f"revin={model_cfg.use_revin}")
        return model.to(device), use_text

    elif 'v2' in exp_name or 'proposed' in exp_name or 'til' in exp_name:
        # ── Proposed Model: MM-iTransformerV2 with TIL ────────────────────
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

        model    = MMiTransformerV2(model_cfg)
        use_text = True
        logger.info("[Build] Model: MMiTransformerV2 (proposed — with TIL)")
        return model.to(device), use_text

    elif 'mm' in exp_name:
        from models.baseline.mm_itransformer.model import MMiTrasnformer
        
        model_cfg= SimpleNamespace(
            seq_len       = cfg.data.history_len,
            pred_len      = cfg.data.forecast_len,
            d_model       = cfg.model.d_model,
            n_heads       = cfg.model.n_heads,
            e_layers      = cfg.model.n_layers,
            d_ff          = cfg.model.d_ff,
            dropout       = cfg.model.dropout,
            activation    = 'gelu',
            embed         = 'timeF',
            freq          = 'd',
            factor        = 1,
            text_embed_dim= cfg.model.text_embed_dim,
            finbert_model = 'ProsusAI/finbert',
            device        = device,
        )

        model = MMiTrasnformer(model_cfg)
        use_text = True
        logger.info("[Build] Model: MMiTransformer (with text)")
        return model.to(device), use_text
        
    else:
        from models.baseline.iTransformer.model import Model
        model_cfg  = SimpleNamespace(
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
        
        model = Model(model_cfg)
        logger.info("[Build] Model: iTransformer (no text)")
        use_text = False                                       # ← ADD
        return model.to(device), use_text   
        

# ── ADD THIS FUNCTION 1: Evaluate on test set ─────────────────────────────
def evaluate_on_test(model, test_dataset, cfg, device, use_text, scaler):
    """Run model on test set and return metrics + predictions."""
    from torch.utils.data import DataLoader
    import numpy as np

    model.eval()
    test_loader = DataLoader(test_dataset, batch_size=cfg.training.batch_size,
                             shuffle=False, num_workers=0)

    all_preds = []
    all_trues = []

    with torch.no_grad():
        for batch in test_loader:
            x = batch['x'].to(device)

            # REPLACE WITH THIS:
            if use_text:
                texts  = batch['text']
                output = model(x, None, None, None, texts)
                pred   = output[0] if isinstance(output, tuple) else output
            else:
                pred = model(x, None, None, None)

            all_preds.append(pred.cpu().numpy())
            all_trues.append(batch['y'].numpy())

    # Shape: [n_samples, pred_len, n_vars]
    preds = np.concatenate(all_preds, axis=0)
    trues = np.concatenate(all_trues, axis=0)

    # ── Inverse transform to original price scale ──────────────────────────
    # preds and trues are normalised [0,1] — we need to invert MinMaxScaler
    # Reshape to 2D for scaler, then reshape back
    n_samples, pred_len, n_vars = preds.shape

    preds_2d = preds.reshape(-1, n_vars)
    trues_2d = trues.reshape(-1, n_vars)

    preds_inv = scaler.inverse_transform(preds_2d).reshape(n_samples, pred_len, n_vars)
    trues_inv = scaler.inverse_transform(trues_2d).reshape(n_samples, pred_len, n_vars)

    # ── Compute metrics ────────────────────────────────────────────────────
    mse  = float(np.mean((preds_inv - trues_inv) ** 2))
    mae  = float(np.mean(np.abs(preds_inv - trues_inv)))
    rmse = float(np.sqrt(mse))
    mape = float(np.mean(np.abs((preds_inv - trues_inv) /
                                 np.clip(np.abs(trues_inv), 1e-8, None))) * 100)

    metrics = {'test_MSE': mse, 'test_MAE': mae,
               'test_RMSE': rmse, 'test_MAPE': mape}

    logger.info("=" * 50)
    logger.info("  TEST SET RESULTS")
    logger.info("=" * 50)
    logger.info(f"  MSE  : {mse:.6f}")
    logger.info(f"  MAE  : {mae:.6f}")
    logger.info(f"  RMSE : {rmse:.6f}")
    logger.info(f"  MAPE : {mape:.4f}%")
    logger.info("=" * 50)

    return metrics, preds_inv, trues_inv


# ── ADD THIS FUNCTION 2: Plot real vs predicted ────────────────────────────
def plot_predictions(preds_inv, trues_inv, cfg, var_idx=0, n_steps=200):
    """
    Plot real vs predicted values for the test set.

    Args:
        preds_inv : inverse-scaled predictions [n_samples, pred_len, n_vars]
        trues_inv : inverse-scaled ground truth [n_samples, pred_len, n_vars]
        cfg       : config object
        var_idx   : which variable to plot (0=Price for gold, 0=EUR for forex)
        n_steps   : how many prediction steps to show on x-axis
    """
    import matplotlib.pyplot as plt
    import numpy as np

    # Flatten: take the LAST predicted step from each sample window
    # This gives one predicted value per day in the test set
    pred_series = preds_inv[:n_steps, -1, var_idx]
    true_series = trues_inv[:n_steps, -1, var_idx]

    # Variable label for the y-axis
    var_labels = {
        'gold_price': ['Gold Price (USD/oz)'],
        'forex':      ['EUR/USD', 'JPY/USD', 'GBP/USD'],
    }
    dataset_name = cfg.data.dataset.lower()
    ylabel = var_labels.get(dataset_name, ['Value'])[var_idx]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(true_series, label='Actual',    color='steelblue',  linewidth=1.5)
    ax.plot(pred_series, label='Predicted', color='darkorange',
            linewidth=1.5, linestyle='--')

    ax.set_title(f'{cfg.experiment.name} — Test Set: Actual vs Predicted ({ylabel})',
                 fontsize=13)
    ax.set_xlabel('Test Step')
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)

    os.makedirs('experiments/results', exist_ok=True)
    save_path = f"experiments/results/{cfg.experiment.name}_predictions.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"[Plot] Saved: {save_path}")
    return save_path


def main():
 
    parser = argparse.ArgumentParser(description='MM-iTransformer Training')
    parser.add_argument(
        '--config',
        type=str,
        default='experiments/configs/mm_itransformer.yaml',
        help='Path to the YAML configuration file.',
    )
    args = parser.parse_args()
 
    cfg = load_config(args.config)
    logger.info(f"[Config] Loaded: {args.config}")
    logger.info(f"         Experiment: {cfg.experiment.name}")
    logger.info(f"         Dataset: {cfg.data.dataset}")
 
    set_seed(cfg.experiment.seed)
 
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"[Device] Using: {device}")
    if device == 'cuda':
        logger.info(f"         GPU: {torch.cuda.get_device_name(0)}")
 
    run = init_mlflow(
        experiment_name=cfg.experiment.name,
        run_name=cfg.experiment.run_name,
        tracking_uri='./mlruns',
    )
    log_config(cfg)   # log all hyperparameters to MLflow
 
    mlflow.set_tags({
        'device':  device,
        'dataset': cfg.data.dataset,
        'seed':    cfg.experiment.seed,
    })
 
    dataset_name = cfg.data.dataset.lower()
    if dataset_name == 'gold_price':
        data_path = 'data/processed/gold_final.csv'
    elif dataset_name == 'forex':
        data_path = 'data/processed/forex_final.csv'
    else:
        raise ValueError(f"Unknown dataset: {cfg.data.dataset}. "
                         f"Choose 'gold_price' or 'forex'.")
 
    logger.info(f"[Data] Loading: {data_path}")
    df = pd.read_csv(data_path, parse_dates=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    logger.info(f"[Data] Loaded: {len(df)} rows | "
                f"{df['Date'].min().date()} → {df['Date'].max().date()}")
 
    train_df, val_df, test_df = temporal_split(
        df,
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
    )
 
    use_text_window = getattr(cfg.data, 'use_text_window', False)
    logger.info(f"[Data] use_text_window: {use_text_window}")

    train_dataset = TimeSeriesTextDataset(
        df=train_df,
        seq_len=cfg.data.history_len,
        pred_len=cfg.data.forecast_len,
        scaler=None,
        use_text_window=use_text_window,
    )

    val_dataset = TimeSeriesTextDataset(
        df=val_df,
        seq_len=cfg.data.history_len,
        pred_len=cfg.data.forecast_len,
        scaler=train_dataset.scaler,
        use_text_window=use_text_window,
    )

    test_dataset = TimeSeriesTextDataset(
        df=test_df,
        seq_len=cfg.data.history_len,
        pred_len=cfg.data.forecast_len,
        scaler=train_dataset.scaler,
        use_text_window=use_text_window,
    )
 
    logger.info(f"[Dataset] Train samples: {len(train_dataset)}")
    logger.info(f"          Val   samples: {len(val_dataset)}")
    logger.info(f"          Test  samples: {len(test_dataset)}")
 
    mlflow.log_params({
        'n_train_samples': len(train_dataset),
        'n_val_samples':   len(val_dataset),
        'n_test_samples':  len(test_dataset),
    })
 
    pin = (device == 'cuda')
 
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,          
        num_workers=0,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,         
        num_workers=0,
        pin_memory=pin,
    )
 
    logger.info(f"[Loader] Batch size: {cfg.training.batch_size} | "
                f"Train batches: {len(train_loader)} | "
                f"Val batches: {len(val_loader)}")
 
    model, use_text = build_model(cfg, device)
 
    total_params    = sum(p.numel() for p in model.parameters())
    trainable_params= sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"[Model] Total params    : {total_params:,}")
    logger.info(f"        Trainable params: {trainable_params:,}")
 
    mlflow.log_params({
        'total_params':     total_params,
        'trainable_params': trainable_params,
        'use_text':         use_text,
        'device':           device,
    })
 
    os.makedirs('experiments/results', exist_ok=True)
    save_config(cfg, f"experiments/results/{cfg.experiment.name}_config.yaml")
    mlflow.log_artifact(f"experiments/results/{cfg.experiment.name}_config.yaml")
 
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        use_text=use_text,
        device=device,
    )
 
    history = trainer.train()
 
    logger.info(f"[Train] Finished. Best val_loss={history['best_val_loss']:.6f} "
                f"at epoch {history['best_epoch']}")
 
    # ── Test set evaluation ────────────────────────────────────────────────
    logger.info("Running evaluation on test set...")
    metrics, preds_inv, trues_inv = evaluate_on_test(
        model=model,
        test_dataset=test_dataset,
        cfg=cfg,
        device=device,
        use_text=use_text,
        scaler=train_dataset.scaler,   # use training scaler for inverse transform
    )

    # Log test metrics to MLflow
    mlflow.log_metrics(metrics)

    # ── Save results to JSON (for easy experiment tracking) ────────────────
    import json
    results_record = {
        'experiment': cfg.experiment.name,
        'dataset':    cfg.data.dataset,
        'metrics':    metrics,
        'best_val_loss': history['best_val_loss'],
        'best_epoch':    history['best_epoch'],
        'config': {
            'd_model':        cfg.model.d_model,
            'n_heads':        cfg.model.n_heads,
            'n_layers':       cfg.model.n_layers,
            'history_len':    cfg.data.history_len,
            'forecast_len':   cfg.data.forecast_len,
            'use_text_window': getattr(cfg.data, 'use_text_window', False),
            'til_type':       getattr(cfg.model, 'til_type', 'learned'),
            'fusion_type':    getattr(cfg.model, 'fusion_type', 'linear'),
            'use_revin':      getattr(cfg.model, 'use_revin', False),
            'lambda_smooth':  getattr(cfg.training, 'lambda_smooth', 0.0),
            'lambda_contrastive': getattr(cfg.training, 'lambda_contrastive', 0.0),
        },
    }
    json_path = f"experiments/results/{cfg.experiment.name}_results.json"
    with open(json_path, 'w') as f:
        json.dump(results_record, f, indent=2)
    logger.info(f"[Results] Saved: {json_path}")
    mlflow.log_artifact(json_path)

    # ── Print clean summary block ──────────────────────────────────────────
    logger.info("=" * 50)
    logger.info(f"  EXPERIMENT : {cfg.experiment.name}")
    logger.info(f"  DATASET    : {cfg.data.dataset}")
    logger.info("  TEST RESULTS:")
    logger.info(f"    MSE  : {metrics['test_MSE']:.6f}")
    logger.info(f"    MAE  : {metrics['test_MAE']:.6f}")
    logger.info(f"    RMSE : {metrics['test_RMSE']:.6f}")
    logger.info(f"    MAPE : {metrics['test_MAPE']:.4f}%")
    logger.info("=" * 50)

    # ── Plot real vs predicted ─────────────────────────────────────────────
    plot_path = plot_predictions(preds_inv, trues_inv, cfg, var_idx=0)
    mlflow.log_artifact(plot_path)

    end_run()

    return model, history, test_dataset
 
if __name__ == '__main__':
    main()
 
