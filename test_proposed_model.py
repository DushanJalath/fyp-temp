"""
test_proposed_model.py
========================
Shape and correctness verification for the proposed model components.

Run from project root:
    python test_proposed_model.py

Tests covered:
    1. TemporalInfluenceLearner — shape, range, gradient
    2. compute_smoothness_loss  — correctness with known inputs
    3. apply_influence_weights  — shape and value correctness
    4. MMiTransformerV2 Gold    — full forward pass [B, 96, 1] → [B, 12, 1]
    5. MMiTransformerV2 Forex   — full forward pass [B, 96, 3] → [B, 12, 3]
    6. Smoothness loss gradient — confirms backprop works end-to-end
"""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import torch
from types import SimpleNamespace


def sep(title):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1: TemporalInfluenceLearner
# ─────────────────────────────────────────────────────────────────────────────
sep("TEST 1 — TemporalInfluenceLearner")

from models.proposed.influence_module import (
    TemporalInfluenceLearner,
    compute_smoothness_loss,
    apply_influence_weights,
)

B        = 4
text_dim = 768   # standalone test with 768 (V2 model uses 1280 = 768+512)
hidden   = 256
pred_len = 12

til = TemporalInfluenceLearner(
    text_dim=text_dim,
    hidden_dim=hidden,
    pred_len=pred_len,
    dropout=0.1,
)
til.eval()

text_emb = torch.randn(B, text_dim)
weights  = til(text_emb)

print(f"\n  Input  text_emb : {tuple(text_emb.shape)}")
print(f"  Output weights  : {tuple(weights.shape)}")
assert weights.shape == (B, pred_len), \
    f"Expected [{B}, {pred_len}], got {weights.shape}"

# Sigmoid outputs are in (0, 1) — NOT summing to 1 like Softmax
assert (weights > 0).all() and (weights < 1).all(), \
    "Sigmoid weights must be strictly in (0, 1)"

print(f"  ✅ Shape correct         : {weights.shape}")
print(f"  ✅ All weights in (0, 1) : min={weights.min().item():.4f}, max={weights.max().item():.4f}")
print(f"  ✅ Note: Sigmoid (not Softmax) — weights are INDEPENDENT, do NOT sum to 1")
print(f"     Row sums ≈ {weights.sum(dim=-1).mean().item():.2f} (not constrained; ~6 at init)")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2: compute_smoothness_loss
# ─────────────────────────────────────────────────────────────────────────────
sep("TEST 2 — compute_smoothness_loss")

# Uniform weights → smoothness loss should be very close to 0
uniform = torch.ones(2, 12) * 0.5
smooth_uniform = compute_smoothness_loss(uniform)
print(f"\n  Uniform weights smoothness loss : {smooth_uniform.item():.6f}")
assert smooth_uniform.item() < 1e-8, "Uniform weights should have ~0 smoothness loss"
print(f"  ✅ Uniform weights → near-zero smoothness loss")

# Jagged weights → should have high smoothness loss
jagged = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0,
                         0.0, 1.0, 0.0, 1.0, 0.0, 1.0]])
smooth_jagged = compute_smoothness_loss(jagged)
print(f"  Jagged weights smoothness loss  : {smooth_jagged.item():.4f}")
assert smooth_jagged.item() > smooth_uniform.item(), \
    "Jagged weights must have higher smoothness loss than uniform"
print(f"  ✅ Jagged weights → high smoothness loss (correctly penalised)")

assert smooth_jagged.ndim == 0, "Smoothness loss must be a scalar"
print(f"  ✅ Returns scalar tensor")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3: apply_influence_weights
# ─────────────────────────────────────────────────────────────────────────────
sep("TEST 3 — apply_influence_weights")

B, H, N = 4, 12, 3
dec_out  = torch.ones(B, H, N)
weights  = torch.zeros(B, H)
weights[:, 0] = 1.0   # all weight on step 0

modulated = apply_influence_weights(dec_out, weights)

print(f"\n  dec_out shape    : {tuple(dec_out.shape)}")
print(f"  weights shape    : {tuple(weights.shape)}")
print(f"  modulated shape  : {tuple(modulated.shape)}")

assert modulated.shape == dec_out.shape, "Output shape must match input shape"

# With H=12 and scaled_weights = weights * H, step 0 gets weight 1.0 * 12 = 12
assert torch.allclose(modulated[:, 0, :], torch.ones(B, N) * H), \
    "Step 0 with weight=1.0 scaled by H=12 should give 12.0"

assert torch.allclose(modulated[:, 1:, :], torch.zeros(B, H-1, N)), \
    "Steps 1+ with weight=0.0 should give 0.0"

print(f"  ✅ Shape preserved: {modulated.shape}")
print(f"  ✅ Weighting correct: step 0 = {H}.0 (weight*H), other steps = 0.0")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 4: MMiTransformerV2 — Gold (N=1)
# ─────────────────────────────────────────────────────────────────────────────
sep("TEST 4 — MMiTransformerV2 Gold dataset (N=1)")

from models.proposed.mm_itransformer_v2 import MMiTransformerV2

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"\n  Device: {device}")

cfg_gold = SimpleNamespace(
    seq_len        = 96,
    pred_len       = 12,
    d_model        = 64,    # small for fast testing
    n_heads        = 4,
    e_layers       = 2,
    d_ff           = 256,
    dropout        = 0.1,
    activation     = 'gelu',
    embed          = 'timeF',
    freq           = 'd',
    factor         = 1,
    text_embed_dim = 768,
    til_hidden_dim = 64,
    finbert_model  = 'ProsusAI/finbert',
    device         = device,
)

B = 4
model_gold = MMiTransformerV2(cfg_gold).to(device)
model_gold.eval()

x_gold = torch.randn(B, 96, 1).to(device)
texts  = [
    "On 2022-11-02, in United States, Fed Interest Rate Decision was reported at 4.00%.",
    "On 2022-12-02, in United States, Non Farm Payrolls was reported at 263K.",
    "No news",
    "On 2023-02-10, in Great Britain, GDP Growth Rate QoQ was reported at -0.3%.",
]

with torch.no_grad():
    pred_gold, weights_gold = model_gold(x_gold, None, None, None, texts)

print(f"\n  Input  x_enc      : {tuple(x_gold.shape)}")
print(f"  Output forecast   : {tuple(pred_gold.shape)}")
print(f"  Output inf weights: {tuple(weights_gold.shape)}")

assert pred_gold.shape    == (B, 12, 1), \
    f"Gold forecast expected [{B},12,1], got {pred_gold.shape}"
assert weights_gold.shape == (B, 12), \
    f"Gold weights expected [{B},12], got {weights_gold.shape}"

# Sigmoid: weights must be in (0,1), NOT sum to 1
assert (weights_gold > 0).all() and (weights_gold < 1).all(), \
    "Sigmoid weights must be in (0,1)"

print(f"  ✅ Gold forecast shape    : {pred_gold.shape}")
print(f"  ✅ Gold weights shape     : {weights_gold.shape}")
print(f"  ✅ Gold weights in (0,1)  : min={weights_gold.min():.4f}, max={weights_gold.max():.4f}")
print(f"  ✅ Row sums (not constrained): {weights_gold.sum(dim=-1).tolist()}")
print(f"  Sample influence weights (sample 0):")
for h in range(12):
    bar = '█' * int(weights_gold[0, h].item() * 40)
    print(f"    t+{h+1:02d}: {weights_gold[0, h].item():.4f}  {bar}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 5: MMiTransformerV2 — Forex (N=3)
# ─────────────────────────────────────────────────────────────────────────────
sep("TEST 5 — MMiTransformerV2 Forex dataset (N=3)")

x_forex = torch.randn(B, 96, 3).to(device)

with torch.no_grad():
    pred_forex, weights_forex = model_gold(x_forex, None, None, None, texts)

print(f"\n  Input  x_enc      : {tuple(x_forex.shape)}")
print(f"  Output forecast   : {tuple(pred_forex.shape)}")
print(f"  Output inf weights: {tuple(weights_forex.shape)}")

assert pred_forex.shape    == (B, 12, 3), \
    f"Forex forecast expected [{B},12,3], got {pred_forex.shape}"
assert weights_forex.shape == (B, 12), \
    f"Forex weights expected [{B},12], got {weights_forex.shape}"
assert (weights_forex > 0).all() and (weights_forex < 1).all(), \
    "Sigmoid weights must be in (0,1)"

print(f"  ✅ Forex forecast shape    : {pred_forex.shape}")
print(f"  ✅ Forex weights shape     : {weights_forex.shape}")
print(f"  ✅ Forex weights in (0,1)  : min={weights_forex.min():.4f}, max={weights_forex.max():.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 6: End-to-end gradient flow (backpropagation)
# ─────────────────────────────────────────────────────────────────────────────
sep("TEST 6 — Gradient flow (end-to-end backpropagation)")

model_gold.train()
x      = torch.randn(B, 96, 1).to(device)
target = torch.randn(B, 12, 1).to(device)

pred, influence_weights = model_gold(x, None, None, None, texts)

mse_loss    = torch.nn.functional.mse_loss(pred, target)
smooth_loss = compute_smoothness_loss(influence_weights)
total_loss  = mse_loss + 0.01 * smooth_loss

total_loss.backward()

til_fc1_grad = model_gold.til.fc1.weight.grad
til_fc2_grad = model_gold.til.fc2.weight.grad

assert til_fc1_grad is not None, "TIL fc1 must have gradients"
assert til_fc2_grad is not None, "TIL fc2 must have gradients"
assert not torch.isnan(til_fc1_grad).any(), "No NaN gradients in TIL fc1"
assert not torch.isnan(til_fc2_grad).any(), "No NaN gradients in TIL fc2"

print(f"\n  MSE loss         : {mse_loss.item():.4f}")
print(f"  Smoothness loss  : {smooth_loss.item():.6f}")
print(f"  Total loss       : {total_loss.item():.4f}")
print(f"  TIL fc1 grad norm: {til_fc1_grad.norm().item():.6f}")
print(f"  TIL fc2 grad norm: {til_fc2_grad.norm().item():.6f}")
print(f"  ✅ Gradients flow through TIL module correctly")
print(f"  ✅ No NaN gradients detected")


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{'═'*60}")
print(f"  ALL 6 TESTS PASSED ✅")
print(f"{'═'*60}")
print(f"""
  Verified:
    ✅ TIL module shape       : [B, 768] → [B, 12]
    ✅ Weights in (0,1)       : Sigmoid — independent per step
    ✅ NOT summing to 1       : Sigmoid ≠ Softmax (by design)
    ✅ Smoothness loss        : uniform→0, jagged→high
    ✅ apply_influence_weights: shape preserved, H-scaled weighting
    ✅ Gold forward           : [B,96,1] → [B,12,1] + [B,12]
    ✅ Forex forward          : [B,96,3] → [B,12,3] + [B,12]
    ✅ Backpropagation        : gradients flow through TIL module

  Next steps:
    1. Run: python training/train.py --config experiments/configs/proposed_gold.yaml
    2. Run: python training/train.py --config experiments/configs/proposed_forex.yaml
    3. Run: python -m evaluation.ablation --dataset gold
    4. Run: python -m evaluation.visualization
""")
