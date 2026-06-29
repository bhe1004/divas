from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dt.core.demonstration import Demonstration, FR3_Q_MAX, FR3_Q_MIN
from dt.core.flow import FlowDiffeomorphism


def _normalize(v: np.ndarray, eps: float = 1e-9, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / (n + eps)


def demo_tangents(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(q, dtype=np.float64)
    T, n = q.shape
    tau = np.empty_like(q)
    tau[:-1] = q[1:] - q[:-1]
    tau[-1] = tau[-2] if T > 1 else np.zeros(n)
    tau_hat = _normalize(tau, axis=1)
    projectors = np.eye(n)[None] - tau_hat[:, :, None] * tau_hat[:, None, :]
    return tau_hat, projectors


def event_gate(T: int, events: dict[str, int] | None = None, notch_width: float = 2.0) -> np.ndarray:
    t = np.arange(T)
    gate = np.sin(np.pi * t / max(T - 1, 1))
    if events:
        for te in events.values():
            gate *= 1.0 - np.exp(-((t - te) ** 2) / (2.0 * notch_width**2))
    return gate


def proximity_activation(d: np.ndarray, d_safe: float, beta: float) -> np.ndarray:
    x = (d_safe - np.asarray(d, dtype=np.float64)) / beta
    return np.logaddexp(0.0, x)


@dataclass(frozen=True)
class DivasOfflineConfig:
    n_augmentations: int = 16
    seed: int = 0
    lambda_d: float = 0.15
    lambda_a: float = 0.1
    delta_max: float | None = 0.25
    sigma_gamma: float = 0.3
    sigma_env: float = 0.3
    rho: float = 0.4
    beta: float = 0.2
    d_safe: float = 0.5
    anchor_tries: int = 20
    flow_time: float = 1.0
    flow_steps: int = 24
    d_min: float = 0.1
    smoothness_thresh: float = 50.0
    event_eps: float = 0.05
    pushforward_tol: float = 1e-2
    q_min: np.ndarray = field(default_factory=lambda: FR3_Q_MIN.copy())
    q_max: np.ndarray = field(default_factory=lambda: FR3_Q_MAX.copy())


@dataclass
class OfflineAugmentationResult:
    demos: list[Demonstration]
    reports: list[dict]
    n_attempted: int
    n_rejected: int


@dataclass
class DeformationContext:
    q: np.ndarray
    P_N: np.ndarray
    d: np.ndarray
    grad: np.ndarray
    sigma_d: np.ndarray
    d_avoid: np.ndarray
    B: np.ndarray
    t_star: int
    d_safe: float


def build_context(demo: Demonstration, field, points: np.ndarray, d_safe: float, beta: float, eps: float = 1e-9):
    q = demo.q
    _, projectors = demo_tangents(q)
    d, grad = field.query(q, points)
    d = np.asarray(d, dtype=np.float64)
    grad = np.asarray(grad, dtype=np.float64)
    sigma_d = proximity_activation(d, d_safe, beta)
    d_avoid = _normalize(np.einsum("tij,tj->ti", projectors, grad), eps=eps, axis=1)
    gate = event_gate(demo.horizon, demo.events)
    t_star = int(np.argmin(d))
    return DeformationContext(
        q=q,
        P_N=projectors,
        d=d,
        grad=grad,
        sigma_d=sigma_d,
        d_avoid=d_avoid,
        B=gate,
        t_star=t_star,
        d_safe=d_safe,
    )


def sample_anchor(
    ctx: DeformationContext,
    field,
    points: np.ndarray,
    rho: float,
    rng: np.random.Generator,
    max_tries: int = 20,
    eps: float = 1e-9,
) -> np.ndarray | None:
    q_star = ctx.q[ctx.t_star]
    projector = ctx.P_N[ctx.t_star]
    for _ in range(max_tries):
        r = rng.standard_normal(q_star.shape[0])
        direction = _normalize(projector @ r, eps=eps)
        anchor = q_star + rho * direction
        d_anchor, _ = field.query(anchor, points)
        if float(d_anchor) > ctx.d_safe:
            return anchor
    return None


def build_deformation(
    ctx: DeformationContext,
    anchor: np.ndarray,
    lambda_d: float,
    lambda_a: float,
    delta_max: float | None = None,
    eps: float = 1e-9,
) -> np.ndarray:
    to_anchor = anchor[None, :] - ctx.q
    d_anchor = _normalize(np.einsum("tij,tj->ti", ctx.P_N, to_anchor), eps=eps, axis=1)
    combo = lambda_d * ctx.sigma_d[:, None] * ctx.d_avoid + lambda_a * d_anchor
    combo = np.einsum("tij,tj->ti", ctx.P_N, combo)
    delta = ctx.B[:, None] * combo
    if delta_max is not None:
        norm = np.linalg.norm(delta, axis=1, keepdims=True)
        delta = delta * np.minimum(1.0, delta_max / (norm + eps))
    return delta


class DemoLiftedField:
    def __init__(
        self,
        demo_q: np.ndarray,
        delta: np.ndarray,
        sigma_gamma: float,
        protected_q: np.ndarray | None = None,
        sigma_env: float | None = None,
        eps: float = 1e-9,
    ):
        self.q0 = np.asarray(demo_q, dtype=np.float64)
        self.delta = np.asarray(delta, dtype=np.float64)
        if self.q0.shape != self.delta.shape:
            raise ValueError("demo_q and delta must share shape (T, D).")
        if sigma_gamma <= 0:
            raise ValueError("sigma_gamma must be positive.")
        self.sigma = float(sigma_gamma)
        self.eps = float(eps)
        self.dim = self.q0.shape[1]
        self.protected = None if protected_q is None else np.atleast_2d(np.asarray(protected_q, dtype=np.float64))
        self.sigma_env = float(sigma_env if sigma_env is not None else sigma_gamma)

    def _weights(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        diff = self.q0 - q[None, :]
        sq = np.einsum("ti,ti->t", diff, diff)
        weights = np.exp(-sq / (2.0 * self.sigma**2))
        return weights, diff

    def _envelope(self, q: np.ndarray) -> tuple[float, np.ndarray]:
        if self.protected is None:
            return 1.0, np.zeros(self.dim)
        pdiff = q[None, :] - self.protected
        u = np.exp(-np.einsum("pi,pi->p", pdiff, pdiff) / (2.0 * self.sigma_env**2))
        factors = 1.0 - u
        envelope = float(np.prod(factors))
        grad = np.zeros(self.dim)
        for p in range(self.protected.shape[0]):
            others = np.prod(np.delete(factors, p))
            grad += others * (u[p] * pdiff[p] / self.sigma_env**2)
        return envelope, grad

    def field(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        weights, _ = self._weights(q)
        envelope, _ = self._envelope(q)
        field = (weights @ self.delta) / (weights.sum() + self.eps)
        return envelope * field

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        weights, diff = self._weights(q)
        numerator = weights @ self.delta
        denominator = weights.sum() + self.eps
        field = numerator / denominator
        d_num = np.einsum("t,ti,tj->ij", weights / self.sigma**2, self.delta, diff)
        d_den = np.einsum("t,tj->j", weights / self.sigma**2, diff)
        jac_field = (d_num * denominator - np.outer(numerator, d_den)) / (denominator * denominator)
        envelope, grad_envelope = self._envelope(q)
        return envelope * jac_field + np.outer(field, grad_envelope)


class DeformationFieldDiffeomorphism(FlowDiffeomorphism):
    def __init__(self, lifted: DemoLiftedField, flow_time: float = 1.0, integration_steps: int = 24):
        self.lifted = lifted
        super().__init__(dim=lifted.dim, flow_time=flow_time, integration_steps=integration_steps)

    def vector_field(self, y: np.ndarray) -> np.ndarray:
        return self.lifted.field(np.asarray(y, dtype=np.float64))

    def vector_field_jacobian(self, y: np.ndarray) -> np.ndarray:
        return self.lifted.jacobian(np.asarray(y, dtype=np.float64))


def min_clearance(demo_k: Demonstration, field, points: np.ndarray) -> float:
    d, _ = field.query(demo_k.q, points)
    return float(np.min(d))


def within_joint_limits(q: np.ndarray, q_min: np.ndarray, q_max: np.ndarray) -> bool:
    return bool(np.all(q >= q_min[None, :]) and np.all(q <= q_max[None, :]))


def smoothness_cost(q: np.ndarray) -> float:
    if q.shape[0] < 3:
        return 0.0
    accel = q[2:] - 2 * q[1:-1] + q[:-2]
    return float(np.sum(accel**2))


def event_error(q_k: np.ndarray, q0: np.ndarray, events: dict[str, int]) -> float:
    if not events:
        return 0.0
    return max(float(np.linalg.norm(q_k[te] - q0[te])) for te in events.values())


def pushforward_error(q_k: np.ndarray, qd_k: np.ndarray, dt: float) -> float:
    if q_k.shape[0] < 3:
        return 0.0
    fd = np.gradient(q_k, dt, axis=0)
    return float(np.max(np.linalg.norm(qd_k - fd, axis=1)))


def filter_demo(demo_k: Demonstration, demo0: Demonstration, field, points: np.ndarray, cfg: DivasOfflineConfig):
    clearance = min_clearance(demo_k, field, points)
    limits_ok = within_joint_limits(demo_k.q, cfg.q_min, cfg.q_max)
    smooth = smoothness_cost(demo_k.q)
    ev = event_error(demo_k.q, demo0.q, demo0.events)
    pf = pushforward_error(demo_k.q, demo_k.qd, demo_k.dt)
    report = {
        "clearance": clearance,
        "limits_ok": limits_ok,
        "smoothness": smooth,
        "event_error": ev,
        "pushforward_error": pf,
    }
    passed = (
        clearance > cfg.d_min
        and limits_ok
        and smooth < cfg.smoothness_thresh
        and ev < cfg.event_eps
        and pf < cfg.pushforward_tol
    )
    return passed, report


class DivasOfflineAugmenter:
    def __init__(self, field, config: DivasOfflineConfig | None = None):
        self.field = field
        self.cfg = config or DivasOfflineConfig()

    def _protected_configs(self, demo: Demonstration) -> np.ndarray:
        idx = [0, demo.horizon - 1] + list(demo.events.values())
        return demo.q[np.unique(idx)]

    def _pushforward(self, demo: Demonstration, diffeo) -> Demonstration:
        q_k = np.empty_like(demo.q)
        qd_k = np.empty_like(demo.qd)
        for t in range(demo.horizon):
            x, jac = diffeo.forward_and_jacobian(demo.q[t])
            q_k[t] = x
            qd_k[t] = jac @ demo.qd[t]
        return Demonstration(q=q_k, qd=qd_k, u=qd_k.copy(), g=demo.g.copy(), dt=demo.dt, events=dict(demo.events))

    def augment(self, demo: Demonstration, points: np.ndarray, n: int | None = None) -> OfflineAugmentationResult:
        cfg = self.cfg
        n = cfg.n_augmentations if n is None else n
        rng = np.random.default_rng(cfg.seed)
        ctx = build_context(demo, self.field, points, cfg.d_safe, cfg.beta)

        demos: list[Demonstration] = []
        reports: list[dict] = []
        attempted = 0
        rejected = 0
        for _ in range(n):
            attempted += 1
            anchor = sample_anchor(ctx, self.field, points, cfg.rho, rng, cfg.anchor_tries)
            if anchor is None:
                rejected += 1
                continue
            delta = build_deformation(ctx, anchor, cfg.lambda_d, cfg.lambda_a, cfg.delta_max)
            lifted = DemoLiftedField(
                demo.q,
                delta,
                cfg.sigma_gamma,
                protected_q=self._protected_configs(demo),
                sigma_env=cfg.sigma_env,
            )
            diffeo = DeformationFieldDiffeomorphism(lifted, cfg.flow_time, cfg.flow_steps)
            demo_k = self._pushforward(demo, diffeo)
            ok, report = filter_demo(demo_k, demo, self.field, points, cfg)
            if ok:
                demos.append(demo_k)
                reports.append(report)
            else:
                rejected += 1
        return OfflineAugmentationResult(demos=demos, reports=reports, n_attempted=attempted, n_rejected=rejected)
