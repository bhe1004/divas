from __future__ import annotations

import numpy as np


class NeuralCDFField:
    """Trained neural CDF wrapper returning numpy distance and q-gradient."""

    def __init__(self, model_path: str, device: str | None = None):
        self.model_path = str(model_path)
        self._device = device
        self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from dt.cdf.model import CDFNet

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
        qb = torch.tensor(q_np.reshape(-1, 7), device=self._device, requires_grad=True)
        pts = torch.tensor(np.asarray(points, dtype=np.float32), device=self._device)
        B, N = qb.shape[0], pts.shape[0]
        pq = torch.cat([pts[None].expand(B, N, 3), qb[:, None].expand(B, N, 7)], dim=-1)
        d = model(pq.reshape(B * N, 10)).reshape(B, N).min(dim=1).values
        grad = torch.autograd.grad(d.sum(), qb)[0]
        d_np = d.detach().cpu().numpy()
        g_np = grad.detach().cpu().numpy()
        if single:
            return float(d_np[0]), g_np[0]
        return d_np.reshape(q_np.shape[:-1]), g_np.reshape(q_np.shape)
