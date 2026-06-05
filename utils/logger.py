"""
utils/logger.py
===============
Centralised logging utility for the research project.

Why a custom logger instead of print()?
- Logs are automatically timestamped
- Log levels (DEBUG, INFO, WARNING, ERROR) allow filtering noise
- Logs are simultaneously written to console AND a log file
- Every experiment produces its own log file saved under experiments/logs/
- Later, we hook this logger into MLflow so logs are stored as artifacts

Usage:
    from utils.logger import get_logger
    logger = get_logger(name="training", log_dir="experiments/logs")
    logger.info("Training started")
    logger.warning("Learning rate is very high")
    logger.error("NaN loss detected!")
"""

import logging
import os
from datetime import datetime
from pathlib import Path


def get_logger(
    name: str,
    log_dir: str = "experiments/logs",
    log_level: int = logging.INFO,
) -> logging.Logger:
    """
    Create and return a configured logger instance.

    Each call with a unique `name` returns the same logger (Python's
    logging module caches loggers by name), so you can safely call
    get_logger("training") from multiple files and they share one logger.

    Args:
        name      (str) : Logical name for the logger, e.g. "training",
                          "preprocessing", "evaluation". This name appears
                          in every log line so you know which module logged it.
        log_dir   (str) : Directory where the .log file will be saved.
                          Defaults to experiments/logs/.
        log_level (int) : Minimum severity level to log.
                          logging.DEBUG   — everything (very verbose)
                          logging.INFO    — normal operational messages ✅
                          logging.WARNING — only warnings and above
                          logging.ERROR   — only errors

    Returns:
        logging.Logger: A fully configured logger with console + file handlers.

    Example log file name:
        experiments/logs/training_2026-03-26_14-35-00.log
    """

    # ── Step 1: Create (or retrieve cached) logger ────────────────────────
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if get_logger is called multiple times
    # with the same name (common in notebooks that re-run cells)
    if logger.handlers:
        return logger

    logger.setLevel(log_level)

    # ── Step 2: Define log message format ─────────────────────────────────
    # Format: [2026-03-26 14:35:00] [INFO] [training] Message here
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # ── Step 3: Console handler (prints to terminal) ──────────────────────
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # ── Step 4: File handler (writes to .log file) ────────────────────────
    # Create the log directory if it does not exist
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    # Each run gets a timestamped log file so logs are never overwritten
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = os.path.join(log_dir, f"{name}_{timestamp}.log")

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.info(f"Logger '{name}' initialised. Log file: {log_file}")

    return logger