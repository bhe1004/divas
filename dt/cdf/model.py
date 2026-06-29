from __future__ import annotations

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, in_dims: int, n_freqs: int = 6):
        super().__init__()
        self.in_dims = in_dims
        self.n_freqs = n_freqs
        self.register_buffer("freqs", 2.0 ** torch.arange(n_freqs) * torch.pi)
        self.out_dims = in_dims * (1 + 2 * n_freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = x[..., None] * self.freqs
        enc = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        enc = enc.flatten(start_dim=-2)
        return torch.cat([x, enc], dim=-1)


class CDFNet(nn.Module):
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
        for width in hidden:
            layers += [nn.Linear(prev, width), act()]
            prev = width
        layers += [nn.Linear(prev, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, pq: torch.Tensor) -> torch.Tensor:
        return self.net(self.encoder(pq)).squeeze(-1)

