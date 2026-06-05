"""
utils/mlflow_setup.py
=====================
MLflow experiment tracking setup for the research project.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHAT IS MLFLOW? (Read this once — it will save you hours)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

MLflow is an experiment tracking tool. Imagine you train your model
100 times with different learning rates, window sizes, and text encoders.
Without MLflow, you'd need spreadsheets to track which run gave which MSE.
MLflow does this automatically.

KEY CONCEPTS you need to know:

  1. EXPERIMENT
     A named group of related runs.
     Example: "mm_itransformer_baseline" is one experiment.
     All runs inside it are attempts to train that specific model.

  2. RUN
     A single training execution. Each run logs:
       - Parameters  : hyperparameters (lr=0.0001, epochs=50, ...)
       - Metrics     : MSE, MAE, RMSE, MAPE per epoch
       - Artifacts   : saved model files, plots, config files
       - Tags        : free-form labels ("dataset=gold_price")

  3. TRACKING URI
     Where MLflow stores all data. We use a local folder:
     ./mlruns/   ← automatically created when you first run anything

  4. UI
     After running an experiment, open a terminal and run:
       mlflow ui
     Then open your browser at http://localhost:5000
     You'll see all experiments, runs, metrics, and plots.

HOW IT FITS INTO YOUR RESEARCH WORKFLOW:
  - Baseline run   → logged as experiment "itransformer_baseline"
  - MM-iTransformer → logged as experiment "mm_itransformer_baseline"
  - Your proposed  → logged as experiment "adaptive_influence_proposed"
  
  In the MLflow UI, you can select all three experiments and compare
  their MSE/MAE side by side in a single table — exactly what you need
  for your results chapter.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Usage:
    from utils.mlflow_setup import init_mlflow, log_config, end_run
    
    run = init_mlflow(experiment_name="mm_itransformer_baseline",
                      run_name="run_01")
    log_config(cfg)                       # logs all hyperparameters
    mlflow.log_metric("val_mse", 0.057)   # log a metric
    end_run()                             # cleanly close the run
"""

import mlflow
from omegaconf import DictConfig
from utils.config import config_to_dict
from utils.logger import get_logger

logger = get_logger("mlflow_setup")


def init_mlflow(
    experiment_name: str,
    run_name: str = None,
    tracking_uri: str = "./mlruns",
) -> mlflow.ActiveRun:
    """
    Initialise an MLflow experiment and start a new run.

    This function must be called ONCE at the beginning of every
    training script or notebook, before any logging happens.

    What happens internally:
      1. MLflow connects to the local ./mlruns folder
      2. It looks for an experiment called `experiment_name`
         - If it doesn't exist, it creates one
         - If it exists, it appends a new run to it
      3. A new run is started and returned

    Args:
        experiment_name (str) : Name of the MLflow experiment.
                                Use the value from your config yaml:
                                cfg.experiment.name
        run_name        (str) : Optional display name for this specific run.
                                Useful to distinguish "run_01", "run_02" etc.
        tracking_uri    (str) : Where MLflow stores data locally.
                                Default: ./mlruns (project root)

    Returns:
        mlflow.ActiveRun: The active run context. You don't need to use
                          the return value directly — MLflow tracks the
                          active run globally after this call.
    """

    # ── Step 1: Tell MLflow where to store data ────────────────────────────
    # ./mlruns/ will be created automatically in your project root
    mlflow.set_tracking_uri(tracking_uri)
    logger.info(f"MLflow tracking URI set to: {tracking_uri}")

    # ── Step 2: Set (or create) the experiment ─────────────────────────────
    # If the experiment doesn't exist yet, MLflow creates it silently
    mlflow.set_experiment(experiment_name)
    logger.info(f"MLflow experiment: '{experiment_name}'")

    # ── Step 3: Start a new run ────────────────────────────────────────────
    # run_name is optional but highly recommended — it appears in the UI
    # and helps you identify runs without opening each one individually
    run = mlflow.start_run(run_name=run_name)
    logger.info(
        f"MLflow run started | run_id: {run.info.run_id} | "
        f"run_name: {run_name or 'auto-generated'}"
    )

    return run


def log_config(cfg: DictConfig) -> None:
    """
    Log all configuration hyperparameters to the active MLflow run.

    This should be called immediately after init_mlflow(), before
    training begins, so every run has its full config recorded.

    MLflow's log_params() has a limit of 100 params per call and
    each value must be a string or primitive. config_to_dict() from
    utils/config.py handles the flattening and conversion.

    Args:
        cfg (DictConfig): The loaded OmegaConf configuration object.

    Example logged params in MLflow UI:
        training.lr          → 0.0001
        training.batch_size  → 32
        model.d_model        → 512
        data.history_len     → 96
    """

    # Convert nested OmegaConf config to flat dict for MLflow
    flat_params = config_to_dict(cfg)

    # MLflow log_params() accepts a dictionary of {str: any} pairs
    mlflow.log_params(flat_params)
    logger.info(f"Logged {len(flat_params)} hyperparameters to MLflow.")


def log_metrics_epoch(
    metrics: dict,
    epoch: int,
) -> None:
    """
    Log a dictionary of metrics for a specific training epoch.

    Call this at the end of every epoch inside your training loop.
    MLflow records the epoch number as the `step`, so you get a
    learning curve (metric vs epoch) automatically in the UI.

    Args:
        metrics (dict) : Dictionary of metric_name → value pairs.
                         Example: {"train_mse": 0.12, "val_mse": 0.09}
        epoch   (int)  : Current epoch number (used as the x-axis step
                         in MLflow's metric plots).

    Usage in training loop:
        for epoch in range(cfg.training.epochs):
            train_loss = train_one_epoch(...)
            val_loss   = validate(...)
            log_metrics_epoch(
                {"train_mse": train_loss, "val_mse": val_loss},
                epoch=epoch
            )
    """

    # step=epoch tells MLflow which epoch these metrics belong to
    # This is what creates the epoch-vs-metric plot in the UI
    mlflow.log_metrics(metrics, step=epoch)


def log_artifact(file_path: str) -> None:
    """
    Upload a file (model checkpoint, plot, config) to the MLflow run.

    Artifacts are files associated with a run. Examples:
      - The best model checkpoint (.pt file)
      - A forecast plot (.png)
      - The resolved config file (.yaml)

    After logging, these files appear in the MLflow UI under the
    "Artifacts" tab of the run, and can be downloaded from there.

    Args:
        file_path (str): Local path to the file to upload.

    Usage:
        log_artifact("experiments/checkpoints/best_model.pt")
        log_artifact("experiments/results/forecast_plot.png")
    """

    mlflow.log_artifact(file_path)
    logger.info(f"MLflow artifact logged: {file_path}")


def end_run() -> None:
    """
    Cleanly end the active MLflow run.

    ALWAYS call this at the end of your training script.
    If you forget, the run status will remain "RUNNING" in the
    MLflow UI instead of showing "FINISHED", which makes it
    confusing to identify completed experiments.

    In notebooks, you can also use this to end a run before
    starting a new one in the same session.
    """

    mlflow.end_run()
    logger.info("MLflow run ended successfully.")