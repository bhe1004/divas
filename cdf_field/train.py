"""Train our neural CDF d = f(p, q) on the generated (x, q, d, g) dataset.

Losses (CDF paper):
  - value:    MSE(f, d)
  - eikonal:  (||∇_q f|| − 1)²            (d is a config-space distance ⇒ unit gradient)
  - gradient: 1 − cos(∇_q f, g_gt)        (align with the away-from-contact direction)
Saves a checkpoint that ``NeuralCDFField`` loads.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cdf_field.model import CDFNet

CUR = Path(__file__).resolve().parent


def _grad_q(model, x, q):
    """f and ∇_q f for input [x, q] (gradient wrt the q part only)."""
    q = q.detach().requires_grad_(True)
    f = model(torch.cat([x, q], dim=-1))
    g = torch.autograd.grad(f.sum(), q, create_graph=True)[0]
    return f, g


def train_cdf(dataset_path: str | Path = CUR / "../outputs/cdf/data.npz",
              out_path: str | Path = CUR / "../outputs/cdf/cdf_net.pt",
              epochs: int = 2000, batch: int = 16384, lr: float = 1e-3,
              w_value: float = 1.0, w_eikonal: float = 0.1, w_gradient: float = 0.1,
              val_frac: float = 0.05, device: str | None = None, log_every: int = 200):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = np.load(dataset_path)
    x = torch.tensor(data["x"], device=device)
    q = torch.tensor(data["q"], device=device)
    d = torch.tensor(data["d"], device=device)
    g = torch.tensor(data["g"], device=device)

    n = x.shape[0]
    perm = torch.randperm(n, device=device)
    n_val = int(n * val_frac)
    val, tr = perm[:n_val], perm[n_val:]

    model = CDFNet(input_dims=10).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        idx = tr[torch.randint(0, tr.shape[0], (batch,), device=device)]
        xb, qb, db, gb = x[idx], q[idx], d[idx], g[idx]
        f, gq = _grad_q(model, xb, qb)
        value = F.mse_loss(f, db)
        eikonal = (gq.norm(dim=1) - 1.0).pow(2).mean()
        gradient = (1.0 - F.cosine_similarity(gq, gb, dim=1)).mean()
        loss = w_value * value + w_eikonal * eikonal + w_gradient * gradient
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

        if epoch % log_every == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                fv = model(torch.cat([x[val], q[val]], dim=-1))
                vmae = (fv - d[val]).abs().mean().item()
            print(f"epoch {epoch:5d}  value={value.item():.4f}  eik={eikonal.item():.4f}  "
                  f"grad={gradient.item():.4f}  val_MAE={vmae:.4f} rad")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "input_dims": 10}, out_path)
    print(f"saved -> {out_path}")
    return out_path


if __name__ == "__main__":
    train_cdf()
