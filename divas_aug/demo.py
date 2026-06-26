"""Demonstration container, demo-source adapter, and dataset I/O.

A ``Demonstration`` is one joint-space trajectory ξ = {q, q̇, u, g}. The input to
DIVAS is currently a simple start→goal spline (``SplineDemoSource``); later this
same ``DemoSource`` interface will be implemented by human teleop logs or task
demos pulled from external repos, without changing the rest of the pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

# FR3 joint limits (rad). Defaults for filtering; can be sourced from
# franka_env's MJCF later. Order matches the 7 arm joints.
FR3_Q_MIN = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])
FR3_Q_MAX = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])


@dataclass
class Demonstration:
    """One joint-space demonstration ξ = {q, q̇, u, g}_{t=0}^{T-1}.

    - ``q``:  (T, 7) joint positions
    - ``qd``: (T, 7) joint velocities  q̇
    - ``u``:  (T, 7) actions (initial impl: u = q̇)
    - ``g``:  (T,)   gripper signal
    - ``dt``: control timestep (s)
    - ``events``: name -> timestep index (grasp/place/release), preserved by augmentation
    """

    q: np.ndarray
    qd: np.ndarray
    u: np.ndarray
    g: np.ndarray
    dt: float = 0.02
    events: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        self.q = np.asarray(self.q, dtype=np.float64)
        self.qd = np.asarray(self.qd, dtype=np.float64)
        self.u = np.asarray(self.u, dtype=np.float64)
        self.g = np.asarray(self.g, dtype=np.float64)
        if not (self.q.shape == self.qd.shape == self.u.shape):
            raise ValueError("q, qd, u must share shape (T, 7).")
        if self.q.shape[0] != self.g.shape[0]:
            raise ValueError("g must have length T.")

    @property
    def horizon(self) -> int:
        return self.q.shape[0]

    @property
    def dim(self) -> int:
        return self.q.shape[1]


class DemoSource(Protocol):
    """Anything that can produce a ``Demonstration``. Swap-in point for future
    human / external-repo demo loaders."""

    def sample(self) -> Demonstration:
        ...


class SplineDemoSource:
    """Smooth start→goal joint trajectory via a minimum-jerk time profile.

    s(τ) = 6τ^5 − 15τ^4 + 10τ^3 has zero velocity/acceleration at both ends, so
    q(0)=q_start, q(T)=q_goal with q̇=0 at the endpoints. Velocities are taken
    analytically from the profile. Optional ``via`` points bend the path.
    """

    def __init__(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        n_steps: int = 100,
        dt: float = 0.02,
        gripper: float | np.ndarray = 0.0,
        events: dict[str, int] | None = None,
    ):
        self.q_start = np.asarray(q_start, dtype=np.float64)
        self.q_goal = np.asarray(q_goal, dtype=np.float64)
        if self.q_start.shape != self.q_goal.shape:
            raise ValueError("q_start and q_goal must share shape (7,).")
        self.n_steps = int(n_steps)
        self.dt = float(dt)
        self.gripper = gripper
        self.events = dict(events or {})

    def sample(self) -> Demonstration:
        T = self.n_steps
        tau = np.linspace(0.0, 1.0, T)                       # normalized time
        s = 6 * tau**5 - 15 * tau**4 + 10 * tau**3           # min-jerk profile
        ds = (30 * tau**4 - 60 * tau**3 + 30 * tau**2)       # ds/dτ
        delta = self.q_goal - self.q_start                   # (7,)
        q = self.q_start[None, :] + s[:, None] * delta[None, :]
        total_time = (T - 1) * self.dt
        qd = (ds[:, None] * delta[None, :]) / max(total_time, 1e-9)  # dq/dt = (dq/dτ)(dτ/dt)
        u = qd.copy()
        if np.isscalar(self.gripper):
            g = np.full(T, float(self.gripper))
        else:
            g = np.asarray(self.gripper, dtype=np.float64)
            if g.shape[0] != T:
                raise ValueError("gripper array must have length n_steps.")
        return Demonstration(q=q, qd=qd, u=u, g=g, dt=self.dt, events=self.events)


# --------------------------------------------------------------------------- #
# Dataset I/O (npz; compatible in spirit with franka_env's recorder)
# --------------------------------------------------------------------------- #
def save_demo(demo: Demonstration, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        q=demo.q, qd=demo.qd, u=demo.u, g=demo.g,
        dt=demo.dt, event_names=np.array(list(demo.events.keys())),
        event_steps=np.array(list(demo.events.values()), dtype=np.int64),
    )


def load_demo(path: str | Path) -> Demonstration:
    data = np.load(path, allow_pickle=False)
    events = {str(n): int(s) for n, s in zip(data["event_names"], data["event_steps"])}
    return Demonstration(
        q=data["q"], qd=data["qd"], u=data["u"], g=data["g"],
        dt=float(data["dt"]), events=events,
    )


def save_dataset(demos: list[Demonstration], out_dir: str | Path, points: np.ndarray | None = None) -> None:
    """Save D_DIVAS as one npz per demo plus the shared obstacle context P_O."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, demo in enumerate(demos):
        save_demo(demo, out_dir / f"demo_{i:04d}.npz")
    if points is not None:
        np.savez(out_dir / "scene.npz", points=np.asarray(points, dtype=np.float64))
