"""Safety/consistency filtering of augmented demonstrations (DIVAS step 13).

Only candidates passing every check enter the dataset:
  - clearance:    min_t d(q_t^k, P_O) > d_min
  - joint limits: q_min ≤ q_t^k ≤ q_max
  - smoothness:   Σ ||q_{t+1} − 2q_t + q_{t-1}||² < threshold
  - event:        ||q_{t_e}^k − q_{t_e}^0|| < ε at preserved events
  - pushforward:  q̇_t^k ≈ finite-diff(q_t^k)   (Jacobian pushforward sanity)
"""
from __future__ import annotations

import numpy as np


def min_clearance(demo_k, field, points) -> float:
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
    """Max mismatch between the pushed-forward velocity and finite-diff of q_k."""
    if q_k.shape[0] < 3:
        return 0.0
    fd = np.gradient(q_k, dt, axis=0)
    return float(np.max(np.linalg.norm(qd_k - fd, axis=1)))


def filter_demo(demo_k, demo0, field, points, cfg) -> tuple[bool, dict]:
    """Return (passed, per-check report)."""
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
