from __future__ import annotations

from pathlib import Path

import numpy as np

from dt.core.demonstration import Demonstration, FR3_Q_MAX, FR3_Q_MIN, SplineDemoSource, load_demo
from dt.offline.config import OfflineDemoConfig


class OfflineDemoBuilder:
    def __init__(self, config: OfflineDemoConfig):
        self.config = config

    def load_or_make(self, path: str | Path | None = None) -> Demonstration:
        if path is not None:
            return load_demo(path)
        return SplineDemoSource(
            self.config.q_start,
            self.config.q_goal,
            n_steps=self.config.steps,
            dt=self.config.dt,
        ).sample()

    def make_starts(self, base_demo: Demonstration) -> list[Demonstration]:
        n_starts = max(1, int(self.config.n_starts))
        demos = [base_demo]
        if n_starts == 1:
            return demos

        rng = np.random.default_rng(self.config.start_seed)
        q_min = FR3_Q_MIN if base_demo.dim == FR3_Q_MIN.shape[0] else np.full(base_demo.dim, -np.inf)
        q_max = FR3_Q_MAX if base_demo.dim == FR3_Q_MAX.shape[0] else np.full(base_demo.dim, np.inf)
        spread = max(0.0, float(self.config.start_spread))
        for _ in range(n_starts - 1):
            q_start = np.clip(base_demo.start + spread * rng.uniform(-1.0, 1.0, base_demo.dim), q_min, q_max)
            demos.append(SplineDemoSource(q_start, base_demo.goal, n_steps=base_demo.horizon, dt=base_demo.dt).sample())
        return demos
