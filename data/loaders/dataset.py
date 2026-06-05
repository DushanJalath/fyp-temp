"""
data/loaders/dataset.py
=======================
PyTorch Dataset class for the text-augmented time series data.

This class bridges the gap between the processed CSV files and the
PyTorch DataLoader that feeds batches into the model during training.

HOW PYTORCH DATASETS WORK:
  PyTorch's Dataset class requires two methods:
    __len__()     → returns total number of samples
    __getitem__() → returns one sample given an index

  DataLoader calls these methods internally to build batches.
  You never call them directly in training — just pass the Dataset
  to DataLoader and it handles everything.

SLIDING WINDOW APPROACH:
  Time series datasets use a sliding window to create samples.
  Given a sequence of T total days:

    Sample 0: x = days[0  : 96],   y = days[96 : 108],  text = text[95]
    Sample 1: x = days[1  : 97],   y = days[97 : 109],  text = text[96]
    Sample 2: x = days[2  : 98],   y = days[98 : 110],  text = text[97]
    ...

  Each sample shifts one day forward. This creates many overlapping
  training examples from a single time series, which is essential
  because financial datasets are small (1000–2000 rows).

  Total samples = T - seq_len - pred_len

  For gold dataset (1279 rows, seq_len=96, pred_len=12):
    Total samples = 1279 - 96 - 12 = 1171 samples

NORMALISATION:
  Raw prices (e.g. gold at ~$1500, EUR at ~1.1) have very different
  scales. We apply MinMaxScaler per column to bring all values
  into [0, 1] range. This is done INSIDE the Dataset class so
  the scaler is always tied to the data it was fit on.

  CRITICAL: The scaler is fit on TRAINING data only, then applied
  to validation and test sets. This prevents data leakage.
  The train/val/test split is done before creating Dataset objects
  in run_preprocessing.py.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler


class TimeSeriesTextDataset(Dataset):
    """
    PyTorch Dataset for text-augmented time series forecasting.

    Each sample contains:
      x    : historical numerical time series [seq_len, n_vars]
      y    : target future values             [pred_len, n_vars]
      text : the event text for the last day of the input window (str)

    Args:
        df              (pd.DataFrame): The fully aligned and processed
                                        DataFrame. Must have 'Date' and
                                        'text' columns. All other columns
                                        are treated as numerical variables.
        seq_len         (int)         : Length of historical input window
                                        (L in the paper). Default: 96.
        pred_len        (int)         : Forecast horizon
                                        (H in the paper). Default: 12.
        scaler          (MinMaxScaler): Optional pre-fit scaler.
                                        - If None: a new scaler is fit on
                                          this dataset (use for training set)
                                        - If provided: use this scaler
                                          (use for val/test sets to prevent
                                           data leakage)
        use_text_window (bool)        : If True, use the 'text_window'
                                        column (multi-day text) instead of
                                        single-day 'text'. Default: False.
    """

    def __init__(
        self,
        df,
        seq_len: int = 96,
        pred_len: int = 12,
        scaler: MinMaxScaler = None,
        use_text_window: bool = False,
    ):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.use_text_window = use_text_window

        # ── Extract numerical columns ──────────────────────────────────────
        # Drop non-numerical columns to get the time series values matrix
        # errors='ignore' handles cases where text_window might not exist
        drop_cols = ['Date', 'text', 'text_window']
        self.values = (
            df.drop(columns=drop_cols, errors='ignore')
              .values
              .astype(np.float32)
        )
        # self.values shape: [n_days, n_vars]
        # e.g. for gold: [1279, 1]  (only Price column)
        # e.g. for forex: [2260, 3] (EUR_USD, JPY_USD, GBP_USD)

        # ── Normalise numerical values ─────────────────────────────────────
        # MinMaxScaler scales each column independently to [0, 1]:
        #   scaled = (x - min) / (max - min)
        # This is critical because:
        #   - Gold price: ~1200 to ~2100 (large absolute values)
        #   - EUR/USD:    ~0.85 to ~1.25 (small absolute values)
        #   Without scaling, gold dominates; after scaling, all equal.
        if scaler is None:
            # Training set: fit a new scaler on this data
            self.scaler = MinMaxScaler()
            self.values = self.scaler.fit_transform(self.values)
        else:
            # Validation / test set: use the training scaler
            # NEVER fit the scaler on val/test — that would leak future info
            self.scaler = scaler
            self.values = self.scaler.transform(self.values)

        # ── Extract text column ────────────────────────────────────────────
        if use_text_window and 'text_window' in df.columns:
            # Use multi-day window text (for your research experiments)
            self.texts = df['text_window'].values
        else:
            # Use single-day text (standard MM-iTransformer approach)
            self.texts = df['text'].values

    def __len__(self) -> int:
        """
        Total number of sliding window samples.

        Formula: n_days - seq_len - pred_len
          We need seq_len days of history + pred_len days of future.
          So the last valid starting index is n_days - seq_len - pred_len.

        Example:
          Gold: 1279 - 96 - 12 = 1171 samples
          Forex: 2260 - 96 - 12 = 2152 samples
        """
        return len(self.values) - self.seq_len - self.pred_len

    def __getitem__(self, idx: int) -> dict:
        """
        Return one sliding window sample.

        The sliding window for sample `idx`:
          Input  window : values[idx         : idx + seq_len]
          Target window : values[idx+seq_len : idx + seq_len + pred_len]
          Text          : texts[idx + seq_len - 1]
                          ← the text from the LAST day of the input window
                          ← this matches the MM-iTransformer paper design:
                            "we incorporate only the most recent day's news"

        Args:
            idx (int): Sample index (0 to len(self)-1)

        Returns:
            dict with keys:
              'x'    : torch.Tensor [seq_len, n_vars]  — historical input
              'y'    : torch.Tensor [pred_len, n_vars] — forecast target
              'text' : str — event text for the last input day
        """
        # ── Numerical windows ──────────────────────────────────────────────
        x_start = idx
        x_end   = idx + self.seq_len
        y_end   = x_end + self.pred_len

        x = self.values[x_start : x_end]   # shape: [seq_len, n_vars]
        y = self.values[x_end   : y_end]   # shape: [pred_len, n_vars]

        # ── Text: use the last day of the input window ─────────────────────
        # Index x_end - 1 = last day of the input window
        # This matches: "we incorporate only the most recent day's news"
        text = self.texts[x_end - 1]

        return {
            "x":    torch.tensor(x, dtype=torch.float32),
            "y":    torch.tensor(y, dtype=torch.float32),
            "text": text,
        }