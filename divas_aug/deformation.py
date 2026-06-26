"""Distance-field-guided deformation of a demonstration (DIVAS steps 4-9).

Pure numpy. Given a demo and a CDF query, build the per-timestep deformation
δ_t^k that (a) pushes away from obstacles along the CDF gradient, (b) follows a
sampled route anchor for diversity, (c) stays in the demo's normal space to
preserve task progression, and (d) is gated to zero at the endpoints/events.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _normalize(v: np.ndarray, eps: float = 1e-9, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / (n + eps)


def demo_tangents(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit tangents τ̂_t and normal-space projectors P_{N,t} = I − τ̂τ̂ᵀ.

    Returns (tau_hat: (T,7), P_N: (T,7,7)). The last tangent repeats the previous.
    """
    q = np.asarray(q, dtype=np.float64)
    T, n = q.shape
    tau = np.empty_like(q)
    tau[:-1] = q[1:] - q[:-1]
    tau[-1] = tau[-2] if T > 1 else np.zeros(n)
    tau_hat = _normalize(tau, axis=1)
    P_N = np.eye(n)[None] - tau_hat[:, :, None] * tau_hat[:, None, :]
    return tau_hat, P_N


def event_gate(T: int, events: dict[str, int] | None = None, notch_width: float = 2.0) -> np.ndarray:
    """Gate B(t): sin profile (zero at both ends), notched to zero at each event."""
    t = np.arange(T)
    B = np.sin(np.pi * t / max(T - 1, 1))
    if events:
        for te in events.values():
            B = B * (1.0 - np.exp(-((t - te) ** 2) / (2.0 * notch_width**2)))
    return B


def proximity_activation(d: np.ndarray, d_safe: float, beta: float) -> np.ndarray:
    """σ_d(t) = softplus((d_safe − d)/β): grows as the demo nears an obstacle."""
    x = (d_safe - np.asarray(d, dtype=np.float64)) / beta
    return np.logaddexp(0.0, x)  # numerically stable softplus


@dataclass
class DeformationContext:
    """Per-demo quantities computed once, reused for every augmentation mode k."""

    q: np.ndarray          # (T, 7)
    P_N: np.ndarray        # (T, 7, 7)
    d: np.ndarray          # (T,)    distance along demo
    grad: np.ndarray       # (T, 7)  ∇_q d (away from obstacle)
    sigma_d: np.ndarray    # (T,)    proximity activation
    d_avoid: np.ndarray    # (T, 7)  normal-projected, normalized safety direction
    B: np.ndarray          # (T,)    event-preserving gate
    t_star: int            # risk phase argmin_t d
    d_safe: float


def build_context(demo, field, points, d_safe: float, beta: float, eps: float = 1e-9) -> DeformationContext:
    q = demo.q
    _, P_N = demo_tangents(q)
    d, grad = field.query(q, points)
    d = np.asarray(d, dtype=np.float64)
    grad = np.asarray(grad, dtype=np.float64)
    sigma_d = proximity_activation(d, d_safe, beta)
    # safety direction = normal-projected CDF gradient, normalized
    d_avoid = _normalize(np.einsum("tij,tj->ti", P_N, grad), eps=eps, axis=1)
    B = event_gate(demo.horizon, demo.events)
    t_star = int(np.argmin(d))
    return DeformationContext(q=q, P_N=P_N, d=d, grad=grad, sigma_d=sigma_d,
                              d_avoid=d_avoid, B=B, t_star=t_star, d_safe=d_safe)


def sample_anchor(ctx: DeformationContext, field, points, rho: float, rng: np.random.Generator,
                  max_tries: int = 20, eps: float = 1e-9) -> np.ndarray | None:
    """Sample a safe route anchor a_k = q_{t*} + ρ v_k, v_k in the normal plane."""
    q_star = ctx.q[ctx.t_star]
    P_N_star = ctx.P_N[ctx.t_star]
    for _ in range(max_tries):
        r = rng.standard_normal(q_star.shape[0])
        v = _normalize(P_N_star @ r, eps=eps)
        a = q_star + rho * v
        d_a, _ = field.query(a, points)
        if float(d_a) > ctx.d_safe:
            return a
    return None


def build_deformation(ctx: DeformationContext, anchor: np.ndarray,
                      lambda_d: float, lambda_a: float, delta_max: float | None = None,
                      eps: float = 1e-9) -> np.ndarray:
    """δ_t^k = B(t) · P_{N,t} [ λ_d σ_d(t) d_avoid(t) + λ_a d_a^k(t) ].

    ``delta_max`` (if given) caps ||δ_t|| so the lifted flow stays a gentle,
    near-rigid warp even when the proximity activation σ_d spikes near obstacles.
    """
    # anchor direction d_a^k(t) = normalize(P_N (a − q_t))
    to_anchor = anchor[None, :] - ctx.q                       # (T, 7)
    d_anchor = _normalize(np.einsum("tij,tj->ti", ctx.P_N, to_anchor), eps=eps, axis=1)
    combo = lambda_d * ctx.sigma_d[:, None] * ctx.d_avoid + lambda_a * d_anchor
    combo = np.einsum("tij,tj->ti", ctx.P_N, combo)           # keep in normal space
    delta = ctx.B[:, None] * combo                            # (T, 7)
    if delta_max is not None:
        norm = np.linalg.norm(delta, axis=1, keepdims=True)
        scale = np.minimum(1.0, delta_max / (norm + eps))
        delta = delta * scale
    return delta
