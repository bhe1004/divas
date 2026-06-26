"""Evaluate a trained neural CDF against fresh, clean projection labels.

Reports value MAE (rad), gradient direction cosine, and eikonal |‖∇‖−1| on a
held-out set generated independently of training — so the numbers reflect true
quality, not the training labels.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cdf_field.data_gen import build_dataset
from cdf_field.field import NeuralCDFField

CUR = Path(__file__).resolve().parent


def evaluate(ckpt: str | Path = CUR / "../outputs/cdf/cdf_net.pt", n_points: int = 1500, seed: int = 999):
    tmp = CUR / "../outputs/cdf/_eval.npz"
    build_dataset(out_path=tmp, n_points=n_points, queries_per_point=32, seed=seed)
    data = np.load(tmp)
    x, q, d, g = data["x"], data["q"], data["d"], data["g"]

    field = NeuralCDFField(ckpt)
    model = field._load()
    device = field._device
    xt = torch.tensor(x, device=device)
    qt = torch.tensor(q, device=device, requires_grad=True)
    f = model(torch.cat([xt, qt], dim=-1))
    grad = torch.autograd.grad(f.sum(), qt)[0]

    d_pred = f.detach().cpu().numpy()
    mae = np.abs(d_pred - d).mean()
    cos = F.cosine_similarity(grad, torch.tensor(g, device=device), dim=1).mean().item()
    eik = (grad.norm(dim=1) - 1.0).abs().mean().item()
    bias = (d_pred - d).mean()
    print("CDF evaluation on held-out clean labels:")
    print(f"  value MAE      = {mae:.4f} rad   (bias {bias:+.4f})")
    print(f"  gradient cos   = {cos:.3f}   (1 = perfect avoidance direction)")
    print(f"  eikonal |∇|-1| = {eik:.3f}")
    Path(tmp).unlink(missing_ok=True)
    return {"mae": mae, "grad_cos": cos, "eikonal": eik}


if __name__ == "__main__":
    evaluate()
