"""Training-data generation for our neural CDF, using the sphere-model SDF.

Clean per-sample labels via PROJECTION: for each (point p, query config q) we
project q onto the contact surface {q' : f_s(p,q')=0} by descending f_s(p,·)²
starting *from q itself*. The reached q* is the nearest contact to that specific
query, giving consistent labels:

    d(p,q)     = ||q − q*||              (config-space distance, radians)
    ∇_q d(p,q) = (q − q*) / ||q − q*||   (unit; away from contact)

This avoids the noise of "min over a shared pool of sampled contacts". Runs on GPU.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from cdf_field.robot import Q_MAX, Q_MIN, fr3_sphere_sdf

CUR = Path(__file__).resolve().parent


def project_to_contact(sdf, points: torch.Tensor, q_init: torch.Tensor, iters: int,
                       lr: float, tol: float, device: str):
    """Project each q_init onto the contact surface of its paired point.
    Returns (q_star, converged_mask)."""
    qmin = torch.tensor(Q_MIN, device=device); qmax = torch.tensor(Q_MAX, device=device)
    q = q_init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([q], lr=lr)
    for _ in range(iters):
        opt.zero_grad()
        f = sdf.sdf_paired(points, q)
        (f.pow(2).sum()).backward()
        opt.step()
        with torch.no_grad():
            q.clamp_(qmin, qmax)
    with torch.no_grad():
        conv = sdf.sdf_paired(points, q).abs() < tol
    return q.detach(), conv


def build_dataset(out_path: str | Path = CUR / "../outputs/cdf/data.npz",
                  n_points: int = 8000, queries_per_point: int = 48,
                  near_frac: float = 0.5, near_noise: float = 0.4,
                  proj_iters: int = 120, proj_lr: float = 0.03, contact_tol: float = 5e-3,
                  bounds=((-0.7, -0.7, 0.0), (0.7, 0.7, 1.1)),
                  seed: int = 0, device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    sdf = fr3_sphere_sdf(device=device, dtype=torch.float32)
    qmin = torch.tensor(Q_MIN, device=device); qmax = torch.tensor(Q_MAX, device=device)

    pts_np = rng.uniform(bounds[0], bounds[1], size=(n_points, 3)).astype(np.float32)
    points = torch.tensor(pts_np, device=device)

    # queries: per point, a mix of random configs (varied d) and contacts+noise (small d).
    P = n_points
    pts_rep = points.repeat_interleave(queries_per_point, dim=0)             # (M,3)
    M = pts_rep.shape[0]
    n_near = int(round(queries_per_point * near_frac))
    # first, find a contact per point by projecting one random seed (for the near queries)
    seed_q = qmin + (qmax - qmin) * torch.rand(P, 7, device=device)
    base_contact, _ = project_to_contact(sdf, points, seed_q, proj_iters, proj_lr, contact_tol, device)
    q_query = qmin + (qmax - qmin) * torch.rand(M, 7, device=device)         # random part
    near_mask = (torch.arange(M, device=device) % queries_per_point) < n_near
    bc_rep = base_contact.repeat_interleave(queries_per_point, dim=0)
    noise = near_noise * torch.randn(M, 7, device=device)
    q_query = torch.where(near_mask[:, None], (bc_rep + noise).clamp(qmin, qmax), q_query)

    # project every query to its own nearest contact -> clean labels
    q_star, conv = project_to_contact(sdf, pts_rep, q_query, proj_iters, proj_lr, contact_tol, device)
    diff = q_query - q_star
    d = diff.norm(dim=1)
    grad = diff / (d[:, None] + 1e-9)
    keep = conv & (d > 1e-4)                                                 # drop degenerate

    X = pts_rep[keep].cpu().numpy().astype(np.float32)
    Q = q_query[keep].cpu().numpy().astype(np.float32)
    D = d[keep].cpu().numpy().astype(np.float32)
    G = grad[keep].cpu().numpy().astype(np.float32)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, x=X, q=Q, d=D, g=G)
    print(f"points={n_points}  queries={M}  kept={keep.sum().item()} ({100*keep.float().mean():.0f}%)")
    print(f"dataset: {len(D)} (x,q,d) triples  |  d[min/mean/max]={D.min():.3f}/{D.mean():.3f}/{D.max():.3f}")
    print(f"saved -> {out_path}")
    return out_path


if __name__ == "__main__":
    build_dataset()
