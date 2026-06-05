"""
check_til_weights.py
Run from project root:
    python check_til_weights.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import torch
import pandas as pd
from types import SimpleNamespace
from torch.utils.data import DataLoader

from data.loaders.dataset import TimeSeriesTextDataset
from models.proposed.mm_itransformer_v2 import MMiTransformerV2

# ── Config (must match your proposed_gold.yaml) ────────────────────────────
CHECKPOINT = "experiments/checkpoints/mm_itransformer_v2_gold_best.pt"
DATA_PATH  = "data/processed/gold_final.csv"
device     = 'cuda' if torch.cuda.is_available() else 'cpu'

# ── Rebuild model (same config as training) ────────────────────────────────
cfg = SimpleNamespace(
    seq_len        = 96,
    pred_len       = 12,
    d_model        = 512,
    n_heads        = 8,
    e_layers       = 3,
    d_ff           = 2048,
    dropout        = 0.1,
    activation     = 'gelu',
    embed          = 'timeF',
    freq           = 'd',
    factor         = 1,
    text_embed_dim = 768,
    til_hidden_dim = 512,   # match your yaml
    finbert_model  = 'ProsusAI/finbert',
    device         = device,
)

model = MMiTransformerV2(cfg).to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()
print(f"\n✅ Checkpoint loaded: {CHECKPOINT}")

# ── Load test data ─────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH, parse_dates=['Date'])
df = df.sort_values('Date').reset_index(drop=True)

n          = len(df)
val_end    = int(n * (0.7 + 0.15))
test_df    = df.iloc[val_end:].reset_index(drop=True)

# Need training scaler — fit on train split
train_df   = df.iloc[:int(n * 0.7)].reset_index(drop=True)
train_ds   = TimeSeriesTextDataset(train_df, seq_len=96, pred_len=12,
                                   scaler=None, use_text_window=False)
test_ds    = TimeSeriesTextDataset(test_df, seq_len=96, pred_len=12,
                                   scaler=train_ds.scaler, use_text_window=False)

test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)
batch       = next(iter(test_loader))

# ── Run inference and extract TIL weights ─────────────────────────────────
with torch.no_grad():
    x      = batch['x'].to(device)
    texts  = batch['text']
    _, weights = model(x, None, None, None, texts)

# ── Print results ──────────────────────────────────────────────────────────
print("\nLearned influence weights (first 3 samples):")
print("=" * 60)

for i in range(3):
    w = weights[i].cpu().numpy()
    print(f"\n  Sample {i+1}")
    print(f"  Text: '{texts[i][:70]}'")
    print(f"  {'─'*50}")
    for h in range(12):
        bar = '█' * int(w[h] * 120)
        print(f"  t+{h+1:02d}: {w[h]:.4f}  {bar}")
    print(f"  Sum = {w.sum():.4f}  |  Max at t+{w.argmax()+1}  |  Min at t+{w.argmin()+1}")

print("\n" + "=" * 60)
print("If all weights ≈ 0.0833 → TIL not learned yet (needs more epochs)")
print("If weights vary          → TIL is learning adaptive patterns ✅")