"""
models/proposed/mm_itransformer_v3.py
======================================
MMiTransformerV3 — configurable architectural improvements over V2.

Improvements controlled via config flags:
  B1  til_type = 'decay'           TemporalDecayLearner (3 structured params)
  C1  fusion_type = 'cross_attn'   Cross-attention fusion (text as K/V, ts as Q)
  F3  use_revin = True             Reversible Instance Normalisation

Improvements at other levels (not handled here):
  A1  use_text_window = True       Multi-day text window (in dataset / config)
  E1  lambda_contrastive > 0       Contrastive TIL loss (in trainer)

iTransformer backbone is UNCHANGED (encoder architecture preserved exactly).
"""

import torch
import torch.nn as nn

from models.baseline.iTransformer.embedding import DataEmbedding_inverted
from models.baseline.iTransformer.encoder   import Encoder, EncoderLayer
from models.baseline.iTransformer.attention import FullAttention, AttentionLayer

from models.baseline.mm_itransformer.text_encoder import FinBERTEncoder
from models.baseline.mm_itransformer.fusion        import TextTimeSeriesFusion
from models.baseline.mm_itransformer.cross_attention import CrossModalAttention

from models.proposed.influence_module import (
    TemporalInfluenceLearner,
    TemporalDecayLearner,
    apply_influence_weights,
)
from models.proposed.revin import RevIN


class MMiTransformerV3(nn.Module):

    def __init__(self, configs):
        super(MMiTransformerV3, self).__init__()

        self.seq_len  = configs.seq_len
        self.pred_len = configs.pred_len

        # ── Config flags ───────────────────────────────────────────────────
        self.til_type    = getattr(configs, 'til_type',    'learned')       # B1
        self.fusion_type = getattr(configs, 'fusion_type', 'linear')        # C1
        self.use_revin   = getattr(configs, 'use_revin',   False)           # F3
        n_vars           = getattr(configs, 'n_vars',      1)               # for RevIN

        text_embed_dim = getattr(configs, 'text_embed_dim', 768)
        til_hidden_dim = getattr(configs, 'til_hidden_dim', 256)
        til_input_dim  = text_embed_dim + configs.d_model  # 768 + 512 = 1280

        # ── F3: Reversible Instance Normalisation ──────────────────────────
        if self.use_revin:
            self.revin = RevIN(num_features=n_vars, affine=True)

        # ── Time-series embedding ──────────────────────────────────────────
        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
        )

        # ── Text encoder (FinBERT, optionally partially unfrozen) ──────────
        unfreeze_n = getattr(configs, 'unfreeze_finbert_layers', 0)
        self.text_encoder = FinBERTEncoder(
            model_name=getattr(configs, 'finbert_model', 'ProsusAI/finbert'),
            device=getattr(configs, 'device', 'cpu'),
            freeze=True,
            unfreeze_last_n_layers=unfreeze_n,
        )

        # ── B1: TIL module ─────────────────────────────────────────────────
        if self.til_type == 'decay':
            self.til = TemporalDecayLearner(
                text_dim   = til_input_dim,
                hidden_dim = til_hidden_dim,
                pred_len   = configs.pred_len,
            )
        else:
            self.til = TemporalInfluenceLearner(
                text_dim   = til_input_dim,
                hidden_dim = til_hidden_dim,
                pred_len   = configs.pred_len,
                dropout    = configs.dropout,
            )

        # ── C1 / Linear: Fusion ────────────────────────────────────────────
        if self.fusion_type == 'cross_attn':
            # Project text to d_model for cross-attention key/value
            self.text_proj_cross   = nn.Linear(text_embed_dim, configs.d_model, bias=True)
            self.cross_attn        = CrossModalAttention(
                d_model = configs.d_model,
                n_heads = configs.n_heads,
                dropout = configs.dropout,
            )
            self.cross_attn_norm   = nn.LayerNorm(configs.d_model)
        else:
            self.fusion = TextTimeSeriesFusion(
                text_embed_dim = text_embed_dim,
                d_model        = configs.d_model,
                dropout        = configs.dropout,
            )

        # ── iTransformer encoder (UNCHANGED) ───────────────────────────────
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=False,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model),
        )

        # ── Projection head ────────────────────────────────────────────────
        self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)

        # ── Text correction branch (same as V2) ────────────────────────────
        self.text_forecast = nn.Sequential(
            nn.Linear(text_embed_dim, 256),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(256, configs.pred_len),
        )
        self.text_gate = nn.Sequential(
            nn.Linear(text_embed_dim, 1),
            nn.Sigmoid(),
        )

        # Zero-init: model starts identical to iTransformer at epoch 0
        nn.init.zeros_(self.text_forecast[-1].weight)
        nn.init.zeros_(self.text_forecast[-1].bias)
        nn.init.constant_(self.text_gate[0].bias, -4.0)  # gate starts nearly closed

        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        finbert_status = f"last {unfreeze_n} layers unfrozen" if unfreeze_n > 0 else "frozen"
        print(f"[MMiTransformerV3] Initialised.")
        print(f"  til_type={self.til_type}  fusion_type={self.fusion_type}  "
              f"use_revin={self.use_revin}")
        print(f"  seq_len={configs.seq_len} | pred_len={configs.pred_len} | "
              f"d_model={configs.d_model}")
        print(f"  Total params     : {total:,}")
        print(f"  Trainable params : {trainable:,}  (FinBERT {finbert_status})")

    # ─────────────────────────────────────────────────────────────────────────

    def forward(
        self,
        x_enc:      torch.Tensor,
        x_mark_enc: torch.Tensor,
        x_dec:      torch.Tensor,
        x_mark_dec: torch.Tensor,
        texts:      list,
    ):
        _, _, N = x_enc.shape

        # ── 1. Normalisation ───────────────────────────────────────────────
        if self.use_revin:
            x_enc = self.revin(x_enc, 'norm')
        else:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(
                torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
            )
            x_enc = x_enc / stdev

        # ── 2. Text encoding ───────────────────────────────────────────────
        text_emb = self.text_encoder(texts)  # [B, 768]

        # ── 3. Time-series embedding ───────────────────────────────────────
        ts_tokens = self.enc_embedding(x_enc, x_mark_enc)  # [B, N, d_model]

        # ── 4. TIL influence weights ───────────────────────────────────────
        ts_summary      = ts_tokens.mean(dim=1)                         # [B, d_model]
        til_input       = torch.cat([text_emb, ts_summary], dim=-1)     # [B, 768+d_model]
        influence_weights = self.til(til_input)                         # [B, pred_len]

        # ── 5. Fusion ──────────────────────────────────────────────────────
        if self.fusion_type == 'cross_attn':
            text_proj  = self.text_proj_cross(text_emb)                 # [B, d_model]
            text_token = text_proj.unsqueeze(1)                         # [B, 1, d_model]
            # ts_tokens attend to text: each variable asks "what from text matters to me?"
            refined, _ = self.cross_attn(ts_tokens, text_token)        # [B, N, d_model]
            combined   = self.cross_attn_norm(ts_tokens + refined)     # [B, N, d_model]
        else:
            combined = self.fusion(ts_tokens, text_emb)                 # [B, N+1, d_model]

        # ── 6. iTransformer encoder ────────────────────────────────────────
        enc_out, _ = self.encoder(combined, attn_mask=None)

        # ── 7. Projection ──────────────────────────────────────────────────
        if self.fusion_type == 'cross_attn':
            # enc_out is [B, N, d_model] — no extra text token
            dec_out_base = self.projection(enc_out).permute(0, 2, 1)            # [B, pred_len, N]
        else:
            # enc_out is [B, N+1, d_model] — slice first N (variable tokens)
            dec_out_base = self.projection(enc_out[:, :N, :]).permute(0, 2, 1)  # [B, pred_len, N]

        # ── 8. Text correction modulated by TIL + gate ────────────────────
        text_correction = self.text_forecast(text_emb)                  # [B, pred_len]
        text_correction = text_correction.unsqueeze(-1).expand(-1, -1, N)  # [B, pred_len, N]
        gate            = self.text_gate(text_emb)                      # [B, 1]
        modulated_text  = (
            text_correction
            * influence_weights.unsqueeze(-1)
            * gate.unsqueeze(-1)
        )
        dec_out = dec_out_base + modulated_text                         # [B, pred_len, N]

        # ── 9. Denormalisation ─────────────────────────────────────────────
        if self.use_revin:
            dec_out = self.revin(dec_out, 'denorm')
        else:
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)

        return dec_out, influence_weights

    def get_influence_weights(
        self,
        x_enc:  torch.Tensor,
        texts:  list,
    ) -> torch.Tensor:
        with torch.no_grad():
            _, influence_weights = self.forward(x_enc, None, None, None, texts)
        return influence_weights
