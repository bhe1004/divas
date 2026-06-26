"""Neural CDF model: d = f(p, q).

A small MLP mapping (workspace point p ∈ R^3, joint config q ∈ R^7) -> scalar
configuration-space distance (radians). A NeRF-style positional encoding on the
raw 10-d input lets the MLP fit the high-frequency CDF (and its gradient, which
DIVAS relies on). Autograd through the encoding gives ∇_q f for the eikonal /
gradient losses and for inference.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """[x, sin(2^k πx), cos(2^k πx)]_{k<L} per input dimension."""

    def __init__(self, in_dims: int, n_freqs: int = 6):
        super().__init__()
        self.in_dims = in_dims
        self.n_freqs = n_freqs
        self.register_buffer("freqs", 2.0 ** torch.arange(n_freqs) * torch.pi)
        self.out_dims = in_dims * (1 + 2 * n_freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = x[..., None] * self.freqs                      # (...,D,L)
        enc = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)  # (...,D,2L)
        enc = enc.flatten(start_dim=-2)                       # (...,D*2L)
        return torch.cat([x, enc], dim=-1)


class CDFNet(nn.Module):
    """MLP regressor for d = f(p, q) with positional encoding."""

    def __init__(
        self,
        input_dims: int = 10,
        hidden: tuple[int, ...] = (512, 512, 256, 256, 128),
        n_freqs: int = 6,
        act: type[nn.Module] = nn.Softplus,
    ):
        super().__init__()
        self.encoder = PositionalEncoding(input_dims, n_freqs)
        layers: list[nn.Module] = []
        prev = self.encoder.out_dims
        for h in hidden:
            layers += [nn.Linear(prev, h), act()]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, pq: torch.Tensor) -> torch.Tensor:
        return self.net(self.encoder(pq)).squeeze(-1)
