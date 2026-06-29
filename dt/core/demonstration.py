from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

FR3_Q_MIN = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])
FR3_Q_MAX = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])


@dataclass
class Demonstration:
    q: np.ndarray
    qd: np.ndarray
    u: np.ndarray | None = None
    g: np.ndarray | None = None
    dt: float = 0.02
    events: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        self.q = np.asarray(self.q, dtype=np.float64)
        self.qd = np.asarray(self.qd, dtype=np.float64)
        if self.q.shape != self.qd.shape:
            raise ValueError("q and qd must share shape (T, D).")
        self.u = self.qd.copy() if self.u is None else np.asarray(self.u, dtype=np.float64)
        if self.u.shape != self.q.shape:
            raise ValueError("u must share shape (T, D).")
        self.g = np.zeros(self.q.shape[0], dtype=np.float64) if self.g is None else np.asarray(self.g, dtype=np.float64)
        if self.g.shape[0] != self.q.shape[0]:
            raise ValueError("g must have length T.")

    @property
    def horizon(self) -> int:
        return self.q.shape[0]

    @property
    def dim(self) -> int:
        return self.q.shape[1]

    @property
    def start(self) -> np.ndarray:
        return self.q[0]

    @property
    def goal(self) -> np.ndarray:
        return self.q[-1]


class DemoSource(Protocol):
    def sample(self) -> Demonstration:
        ...


class SplineDemoSource:
    def __init__(self, q_start: np.ndarray, q_goal: np.ndarray, n_steps: int = 100, dt: float = 0.02):
        self.q_start = np.asarray(q_start, dtype=np.float64)
        self.q_goal = np.asarray(q_goal, dtype=np.float64)
        self.n_steps = int(n_steps)
        self.dt = float(dt)

    def sample(self) -> Demonstration:
        tau = np.linspace(0.0, 1.0, self.n_steps)
        s = 6.0 * tau**5 - 15.0 * tau**4 + 10.0 * tau**3
        ds = 30.0 * tau**4 - 60.0 * tau**3 + 30.0 * tau**2
        delta = self.q_goal - self.q_start
        q = self.q_start[None, :] + s[:, None] * delta[None, :]
        total_time = max((self.n_steps - 1) * self.dt, 1e-9)
        qd = (ds[:, None] * delta[None, :]) / total_time
        return Demonstration(q=q, qd=qd, dt=self.dt)


def load_demo(path: str | Path) -> Demonstration:
    data = np.load(path, allow_pickle=False)
    events = {}
    if "event_names" in data and "event_steps" in data:
        events = {str(n): int(s) for n, s in zip(data["event_names"], data["event_steps"])}
    u = data["u"] if "u" in data else None
    g = data["g"] if "g" in data else None
    return Demonstration(q=data["q"], qd=data["qd"], u=u, g=g, dt=float(data["dt"]), events=events)
