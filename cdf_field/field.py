"""Stable seam between the (A) neural-CDF work and the (B) DIVAS pipeline.

Everything in ``divas_aug`` depends ONLY on the ``CDFField.query`` contract below,
so the neural-CDF internals (model/data_gen/train) can change freely without
touching the augmentation pipeline.

Contract
--------
``query(q, points) -> (d, grad)`` where, following the CDF paper, distance is in
RADIANS (configuration-space / joint distance to contact):

- ``q``:      (7,) or (T, 7) joint configuration(s).
- ``points``: (N, 3) workspace obstacle points  P_O.
- ``d``:      ()  or (T,)     d(q, P_O) = min over points of the CDF.
- ``grad``:   (7,) or (T, 7)  ∇_q d   (points away from the obstacle set).

``NeuralCDFField`` is the real implementation (filled in step (A)).
``AnalyticStubField`` is a runnable stand-in so the DIVAS pipeline can be built
and tested before the network exists.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class CDFField(Protocol):
    """The one interface the DIVAS pipeline is allowed to depend on."""

    def query(self, q: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ...


class AnalyticStubField:
    """Runnable stand-in for the neural CDF (no torch, no training).

    Pretends the scene is summarised by a fixed set of *contact configurations*
    ``obstacle_configs`` (M, 7) — the joint configs at which the robot would touch
    an obstacle. It then returns the joint-space distance to the nearest one,
    which has exactly the CDF semantics (distance in radians, gradient pointing
    away from contact). The real field will instead derive contact configs from
    the 3D ``points`` via the learned network; this stub ignores ``points``.
    """

    def __init__(self, obstacle_configs: np.ndarray, eps: float = 1e-9):
        self.Q = np.atleast_2d(np.asarray(obstacle_configs, dtype=np.float64))  # (M, 7)
        if self.Q.shape[1] != 7:
            raise ValueError("obstacle_configs must have shape (M, 7).")
        self.eps = eps

    def query(self, q: np.ndarray, points: np.ndarray | None = None):
        q = np.asarray(q, dtype=np.float64)
        single = q.ndim == 1
        qb = np.atleast_2d(q)                              # (T, 7)
        diff = qb[:, None, :] - self.Q[None, :, :]         # (T, M, 7)
        dist = np.linalg.norm(diff, axis=-1)               # (T, M)
        j = np.argmin(dist, axis=1)                        # (T,)
        rows = np.arange(qb.shape[0])
        d = dist[rows, j]                                  # (T,)
        nearest = self.Q[j]                                # (T, 7)
        grad = (qb - nearest) / (d[:, None] + self.eps)    # (T, 7), away from contact
        if single:
            return float(d[0]), grad[0]
        return d, grad


class NeuralCDFField:
    """Real CDF backed by our trained network.

    Loads ``CDFNet`` from a checkpoint and wraps torch autograd so ``query``
    returns numpy ``(d, grad)`` matching the :class:`CDFField` contract:
    d(q, P_O) = min over points of f(p, q); ∇_q d via autograd.
    """

    def __init__(self, model_path: str, device: str | None = None):
        self.model_path = str(model_path)
        self._device = device
        self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from cdf_field.model import CDFNet
            self._device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(self.model_path, map_location=self._device, weights_only=False)
            model = CDFNet(input_dims=ckpt.get("input_dims", 10))
            model.load_state_dict(ckpt["state_dict"])
            self._model = model.to(self._device).eval()
        return self._model

    def query(self, q: np.ndarray, points: np.ndarray):
        import torch
        model = self._load()
        q_np = np.asarray(q, dtype=np.float32)
        single = q_np.ndim == 1
        qb = torch.tensor(q_np.reshape(-1, 7), device=self._device, requires_grad=True)  # (B,7)
        pts = torch.tensor(np.asarray(points, dtype=np.float32), device=self._device)    # (N,3)
        B, N = qb.shape[0], pts.shape[0]
        pq = torch.cat([pts[None].expand(B, N, 3), qb[:, None].expand(B, N, 7)], dim=-1)
        d = model(pq.reshape(B * N, 10)).reshape(B, N).min(dim=1).values                 # (B,)
        grad = torch.autograd.grad(d.sum(), qb)[0]                                        # (B,7)
        d_np = d.detach().cpu().numpy()
        g_np = grad.detach().cpu().numpy()
        if single:
            return float(d_np[0]), g_np[0]
        return d_np.reshape(q_np.shape[:-1]), g_np.reshape(q_np.shape)
