"""Lift a curve deformation δ to a joint-space vector field W_k, then turn it into
a diffeomorphism Φ_k by flowing it — reusing the existing RK4 + variational-equation
engine in ``dt_algo`` with NO edits (we subclass and override only the vector field).

The lift is a smooth Gaussian-kernel *weighted average* (Nadaraya–Watson) of the
per-phase deformations — the differentiable realisation of "nearest-phase
weighting". Normalising by Σ w_t bounds the field by max||δ_t|| regardless of how
densely the demo is sampled (an un-normalised sum would scale with sampling
density). A hard argmin would instead make W_k discontinuous and break the
variational-equation Jacobian. A smooth envelope E(q) forces the field to zero at
protected configurations (demo endpoints + events) so the flow fixes them exactly:

  W_k(q) = E(q) · [Σ_t w_t(q) δ_t] / [Σ_t w_t(q) + ε],
  w_t(q) = exp(−||q − q0_t||² / (2 σ_Γ²)),
  E(q)   = ∏_{p∈protected} (1 − exp(−||q − q0_p||² / (2 σ_e²))).

Φ_k(q) = Flow¹_{W_k}(q) and J_{Φ_k}(q) come from the inherited
``forward_and_jacobian`` (RK4 integrating state + variational equation together).
"""
from __future__ import annotations

import numpy as np

from dt_algo.diffeomorphic_transform import FlowGoalDiffeomorphism


class DemoLiftedField:
    """The vector field W_k(q) and its analytic Jacobian, lifted from demo-on-curve δ.

    Smooth kernel blend over all demo phases, so W_k is C∞ and its Jacobian is
    consistent with the flow (required for a correct pushforward Jacobian).
    """

    def __init__(self, demo_q: np.ndarray, delta: np.ndarray, sigma_gamma: float,
                 protected_q: np.ndarray | None = None, sigma_env: float | None = None,
                 eps: float = 1e-9):
        self.q0 = np.asarray(demo_q, dtype=np.float64)        # (T, 7)
        self.delta = np.asarray(delta, dtype=np.float64)      # (T, 7)
        if self.q0.shape != self.delta.shape:
            raise ValueError("demo_q and delta must share shape (T, 7).")
        if sigma_gamma <= 0:
            raise ValueError("sigma_gamma must be positive.")
        self.sigma = float(sigma_gamma)
        self.eps = float(eps)
        self.dim = self.q0.shape[1]
        self.protected = (None if protected_q is None
                          else np.atleast_2d(np.asarray(protected_q, dtype=np.float64)))  # (P, 7)
        self.sigma_env = float(sigma_env if sigma_env is not None else sigma_gamma)

    def _weights(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        diff = self.q0 - q[None, :]                           # (T, 7), q0_t − q
        sq = np.einsum("ti,ti->t", diff, diff)                # (T,)
        w = np.exp(-sq / (2.0 * self.sigma**2))               # (T,)
        return w, diff

    def _envelope(self, q: np.ndarray) -> tuple[float, np.ndarray]:
        """E(q) and ∇E(q): smooth product that vanishes at protected configs."""
        if self.protected is None:
            return 1.0, np.zeros(self.dim)
        pdiff = q[None, :] - self.protected                  # (P, 7), q − c_p
        u = np.exp(-np.einsum("pi,pi->p", pdiff, pdiff) / (2.0 * self.sigma_env**2))  # (P,)
        g = 1.0 - u                                          # (P,) factors
        E = float(np.prod(g))
        # ∂g_p/∂q = u_p (q − c_p)/σ_e² ;  ∇E = E Σ_p (1/g_p) ∂g_p  (E=0 if any g_p=0)
        grad = np.zeros(self.dim)
        for p in range(self.protected.shape[0]):
            others = np.prod(np.delete(g, p))
            grad += others * (u[p] * pdiff[p] / self.sigma_env**2)
        return E, grad

    def field(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        w, _ = self._weights(q)
        E, _ = self._envelope(q)
        F = (w @ self.delta) / (w.sum() + self.eps)           # weighted average -> (7,)
        return E * F

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        w, diff = self._weights(q)
        N = w @ self.delta                                    # (7,)  Σ w_t δ_t
        D = w.sum() + self.eps                                # scalar Σ w_t
        F = N / D                                             # weighted average
        # ∂w_t/∂q_j = w_t (q0_{t,j} − q_j)/σ²
        dN = np.einsum("t,ti,tj->ij", w / self.sigma**2, self.delta, diff)  # ∂N_i/∂q_j
        dD = np.einsum("t,tj->j", w / self.sigma**2, diff)    # ∂D/∂q_j
        JF = (dN * D - np.outer(N, dD)) / (D * D)             # quotient rule -> (7, 7)
        E, gradE = self._envelope(q)
        return E * JF + np.outer(F, gradE)                    # product rule


class DeformationFieldDiffeomorphism(FlowGoalDiffeomorphism):
    """Φ_k = flow of W_k, reusing the parent RK4/variational-equation integrator.

    We bypass the parent's tube-specific ``__init__`` and only set the attributes
    the inherited integrator needs, then override the vector field with W_k.
    ``centerline_speed`` is set to 1.0 purely as the parent's "field is active"
    guard (the parent integrator short-circuits to identity when it is 0).
    """

    def __init__(self, lifted: DemoLiftedField, flow_time: float = 1.0,
                 integration_steps: int = 24, eps: float = 1e-12):
        self.lifted = lifted
        self.dim = lifted.dim
        self.flow_time = float(flow_time)
        self.integration_steps = int(integration_steps)
        self.centerline_speed = 1.0  # nonzero => parent integrator stays active
        self.eps = eps

    def vector_field(self, y: np.ndarray) -> np.ndarray:
        return self.lifted.field(np.asarray(y, dtype=np.float64))

    def vector_field_jacobian(self, y: np.ndarray) -> np.ndarray:
        return self.lifted.jacobian(np.asarray(y, dtype=np.float64))
