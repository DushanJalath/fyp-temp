import torch
import torch.nn as nn
from math import sqrt


class CrossModalAttention(nn.Module):
    """
    Multi-head cross-modal attention.
    Used for C1 fusion: ts_tokens (Query) attend to text (Key/Value).
    """

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        dropout: float = 0.1,
    ):
        super(CrossModalAttention, self).__init__()

        assert d_model % n_heads == 0, \
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k     = d_model // n_heads
        self.scale   = 1.0 / sqrt(self.d_k)

        self.query_proj = nn.Linear(d_model, d_model, bias=False)
        self.key_proj   = nn.Linear(d_model, d_model, bias=False)
        self.value_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj   = nn.Linear(d_model, d_model, bias=False)
        self.dropout    = nn.Dropout(p=dropout)

    def forward(
        self,
        query:            torch.Tensor,
        context:          torch.Tensor,
        return_attention: bool = False,
    ):
        """
        Args:
            query   : [B, Lq, d_model]  — time-series tokens (queries)
            context : [B, Lc, d_model]  — text tokens (keys / values)
        Returns:
            output  : [B, Lq, d_model]
            weights : [B, n_heads, Lq, Lc] if return_attention else None
        """
        B, Lq, _ = query.shape
        _, Lc, _ = context.shape
        H  = self.n_heads
        dk = self.d_k

        Q = self.query_proj(query).view(B, Lq, H, dk).transpose(1, 2)    # [B, H, Lq, dk]
        K = self.key_proj(context).view(B, Lc, H, dk).transpose(1, 2)    # [B, H, Lc, dk]
        V = self.value_proj(context).view(B, Lc, H, dk).transpose(1, 2)  # [B, H, Lc, dk]

        scores  = torch.matmul(Q, K.transpose(-2, -1)) * self.scale       # [B, H, Lq, Lc]
        weights = self.dropout(torch.softmax(scores, dim=-1))

        attended = torch.matmul(weights, V)                                # [B, H, Lq, dk]
        attended = attended.transpose(1, 2).contiguous().view(B, Lq, -1)  # [B, Lq, d_model]
        output   = self.out_proj(attended)

        return output, (weights if return_attention else None)
