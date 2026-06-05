"""
utils/config.py
===============
Configuration management for the research project.

Why YAML configs instead of hardcoding hyperparameters?
- Changing a hyperparameter does NOT require touching model code
- Every experiment's config is saved by MLflow, making it fully reproducible
- You can compare two runs and immediately see which params differed
- Clean separation: code is logic, config is data

This module loads .yaml config files and returns them as OmegaConf
DictConfig objects, which support dot-access (cfg.model.d_model)
instead of dictionary access (cfg["model"]["d_model"]).

Usage:
    from utils.config import load_config
    cfg = load_config("experiments/configs/mm_itransformer.yaml")
    print(cfg.model.d_model)      # dot-access
    print(cfg.training.lr)        # nested dot-access
"""

import os
from pathlib import Path
from typing import Union

import yaml
from omegaconf import DictConfig, OmegaConf


def load_config(config_path: Union[str, Path]) -> DictConfig:
    """
    Load a YAML configuration file and return it as an OmegaConf DictConfig.

    OmegaConf DictConfig advantages over plain dict:
    - Dot-access:     cfg.training.lr  instead of  cfg["training"]["lr"]
    - Read-only mode: prevent accidental mutation during training
    - Merging:        easily override specific keys from command line
    - Type safety:    catches typos in key names early

    Args:
        config_path (str | Path): Path to the .yaml config file.

    Returns:
        DictConfig: The loaded configuration as an OmegaConf object.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError:        If the file is not valid YAML.
    """

    config_path = Path(config_path)

    # ── Validate file exists ───────────────────────────────────────────────
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            f"Make sure you are running from the project root directory."
        )

    # ── Load raw YAML ──────────────────────────────────────────────────────
    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)

    if raw_config is None:
        raise ValueError(f"Config file is empty: {config_path}")

    # ── Convert to OmegaConf DictConfig ───────────────────────────────────
    cfg = OmegaConf.create(raw_config)

    return cfg


def config_to_dict(cfg: DictConfig) -> dict:
    """
    Flatten an OmegaConf DictConfig into a plain Python dictionary.

    This is used when logging hyperparameters to MLflow, because
    MLflow's mlflow.log_params() expects a flat dictionary where
    keys are strings and values are primitives (int, float, str).

    Nested keys are joined with dots:
        cfg.model.d_model = 512  →  {"model.d_model": 512}
        cfg.training.lr   = 1e-4 →  {"training.lr": 0.0001}

    Args:
        cfg (DictConfig): The OmegaConf config object to flatten.

    Returns:
        dict: A flat dictionary suitable for mlflow.log_params().
    """

    # OmegaConf.to_container converts DictConfig → nested plain dict
    # resolve=True evaluates any interpolations (e.g. ${model.d_model})
    nested_dict = OmegaConf.to_container(cfg, resolve=True)

    # ── Recursive flattening helper ────────────────────────────────────────
    def _flatten(d: dict, parent_key: str = "", sep: str = ".") -> dict:
        """
        Recursively flatten a nested dictionary.

        Args:
            d          : The (possibly nested) dictionary to flatten.
            parent_key : The accumulated key prefix from parent levels.
            sep        : Separator between nested key levels.

        Returns:
            A flat dictionary with concatenated keys.
        """
        items = {}
        for key, value in d.items():
            # Build the full key by joining parent key and current key
            full_key = f"{parent_key}{sep}{key}" if parent_key else key

            if isinstance(value, dict):
                # Recurse into nested dicts
                items.update(_flatten(value, full_key, sep))
            else:
                # Leaf value — store directly
                items[full_key] = value
        return items

    return _flatten(nested_dict)


def save_config(cfg: DictConfig, save_path: Union[str, Path]) -> None:
    """
    Save an OmegaConf DictConfig back to a YAML file.

    Useful for saving the resolved config alongside model checkpoints,
    so you always know exactly which hyperparameters produced a given
    saved model.

    Args:
        cfg       (DictConfig)  : The config object to save.
        save_path (str | Path)  : Where to write the .yaml file.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w", encoding="utf-8") as f:
        OmegaConf.save(cfg, f)

    print(f"[Config] Saved config to: {save_path}")