"""
models/proposed/revin.py
========================
Reversible Instance Normalisation (RevIN) — Kim et al., 2022.

Improvement F3: replaces plain instance norm with learnable affine RevIN,
which better handles distribution shift between training and test periods.

Usage in model forward:
    # Normalize at input
    x = self.revin(x, 'norm')          # stores mean/std internally
    # ... forward pass ...
    # Denormalize at output
    out = self.revin(out, 'denorm')    # uses stored mean/std
"""

import torch
import torch.nn as nn


class RevIN(nn.Module):
    """
    Reversible Instance Normalisation with per-variable learnable affine transform.

    Args:
        num_features : number of input variables (N); gold=1, forex=3
        eps          : numerical stability constant
        affine       : whether to use learnable gamma/beta parameters
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps          = eps
        self.affine       = affine

        if affine:
            # Per-variable scale and shift, initialised to identity
            self.gamma = nn.Parameter(torch.ones(1, 1, num_features))
            self.beta  = nn.Parameter(torch.zeros(1, 1, num_features))

        # Stored during norm, used during denorm
        self._mean = None
        self._std  = None

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        """
        Args:
            x    : [B, L, N]
            mode : 'norm' (forward / input) or 'denorm' (inverse / output)
        """
        if mode == 'norm':
            return self._normalize(x)
        elif mode == 'denorm':
            return self._denormalize(x)
        raise ValueError(f"RevIN mode must be 'norm' or 'denorm', got '{mode}'")

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        # Store statistics for denormalisation
        self._mean = x.mean(dim=1, keepdim=True).detach()  # [B, 1, N]
        self._std  = torch.sqrt(
            torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps
        )                                                    # [B, 1, N]

        x = (x - self._mean) / self._std

        if self.affine:
            x = x * self.gamma + self.beta

        return x

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self._mean is None or self._std is None:
            raise RuntimeError("RevIN.denorm called before norm — call norm first.")

        if self.affine:
            x = (x - self.beta) / (self.gamma + self.eps)

        x = x * self._std + self._mean

        return x
