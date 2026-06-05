"""
utils/seed.py
=============
Reproducibility utility for the research project.

In deep learning research, results must be reproducible across runs.
This module sets all relevant random seeds — Python, NumPy, PyTorch
(CPU and GPU) — so that every experiment can be exactly replicated
given the same seed value.

Usage:
    from utils.seed import set_seed
    set_seed(42)   # Call once at the start of every script/notebook
"""

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for full reproducibility across all libraries.

    This is critical in research because:
    - Weight initialization is random → different seeds → different results
    - Data shuffling order affects training dynamics
    - Dropout mask selection is random

    By fixing all seeds to the same value, two runs with identical configs
    will produce identical results, which is required for fair comparison
    between your baseline (MM-iTransformer) and your proposed model.

    Args:
        seed (int): The seed value to use. Default is 42.
                    You should log this value with MLflow so every
                    experiment knows which seed was used.
    """

    # ── 1. Python built-in random ──────────────────────────────────────────
    # Used internally by Python's random sampling functions
    random.seed(seed)

    # ── 2. NumPy random ────────────────────────────────────────────────────
    # Used by pandas operations and any numpy-based data augmentation
    np.random.seed(seed)

    # ── 3. PyTorch CPU ─────────────────────────────────────────────────────
    # Controls weight initialisation and dropout on CPU
    torch.manual_seed(seed)

    # ── 4. PyTorch GPU (CUDA) ──────────────────────────────────────────────
    # Your RTX 4050 uses CUDA; this seeds the GPU random number generator
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)   # In case of multi-GPU setup

    # ── 5. CUDA deterministic behaviour ───────────────────────────────────
    # Forces CUDA to use deterministic algorithms where possible.
    # NOTE: This may slightly slow down training but ensures reproducibility.
    # Set to False if speed is more important than strict reproducibility.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # ── 6. OS-level seed ──────────────────────────────────────────────────
    # Some libraries use the PYTHONHASHSEED environment variable
    os.environ["PYTHONHASHSEED"] = str(seed)

    print(f"[Seed] All random seeds set to {seed} for reproducibility.")